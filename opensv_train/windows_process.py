"""Windows process groups used by the lightweight GUI and Flat renderer."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import threading


class WindowsProcesses:
    """Keep all process operations tied to handles created by this comparison."""
    def __init__(self):
        if os.name != 'nt':
            raise ValueError('Direct Flat comparison currently requires Windows')
        self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        self.user = ctypes.WinDLL('user32', use_last_error=True)
        size = ctypes.c_size_t

        class ProcessEntry(ctypes.Structure):
            _fields_ = [('size', wintypes.DWORD), ('usage', wintypes.DWORD), ('pid', wintypes.DWORD),
                        ('heap', size), ('module', wintypes.DWORD), ('threads', wintypes.DWORD),
                        ('ppid', wintypes.DWORD), ('priority', wintypes.LONG), ('flags', wintypes.DWORD), ('name', wintypes.WCHAR * 260)]
        self.ProcessEntry = ProcessEntry
        signatures = {
            'CreateToolhelp32Snapshot': ([wintypes.DWORD, wintypes.DWORD], wintypes.HANDLE),
            'Process32FirstW': ([wintypes.HANDLE, ctypes.POINTER(ProcessEntry)], wintypes.BOOL),
            'Process32NextW': ([wintypes.HANDLE, ctypes.POINTER(ProcessEntry)], wintypes.BOOL),
            'CloseHandle': ([wintypes.HANDLE], wintypes.BOOL),
            'OpenProcess': ([wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE),
            'GetProcessTimes': ([wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4], wintypes.BOOL),
            'GetExitCodeProcess': ([wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL),
            'CreateJobObjectW': ([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            'SetInformationJobObject': ([wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
            'AssignProcessToJobObject': ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            'IsProcessInJob': ([wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)], wintypes.BOOL),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.kernel, name); function.argtypes = args; function.restype = result

    def entries(self):
        handle = self.kernel.CreateToolhelp32Snapshot(2, 0)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            item = self.ProcessEntry(); item.size = ctypes.sizeof(item)
            more = self.kernel.Process32FirstW(handle, ctypes.byref(item))
            result = []
            while more:
                result.append(dict(pid=item.pid, ppid=item.ppid, name=item.name))
                more = self.kernel.Process32NextW(handle, ctypes.byref(item))
            return result
        finally:
            self.kernel.CloseHandle(handle)

    def created(self, pid):
        handle = self.kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            code = wintypes.DWORD()
            if not self.kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
                return None
            times = [wintypes.FILETIME() for _ in range(4)]
            if not self.kernel.GetProcessTimes(handle, *[ctypes.byref(value) for value in times]):
                return None
            return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        finally:
            self.kernel.CloseHandle(handle)

    def job(self):
        class Basic(ctypes.Structure):
            _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong), ('flags', wintypes.DWORD),
                        ('minimum', ctypes.c_size_t), ('maximum', ctypes.c_size_t), ('active', wintypes.DWORD),
                        ('affinity', ctypes.c_size_t), ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]
        class Extended(ctypes.Structure):
            _fields_ = [('basic', Basic), ('io', ctypes.c_ulonglong * 6), ('memory', ctypes.c_size_t * 4)]
        limits = Extended(); limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        handle = self.kernel.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self.kernel.CloseHandle(handle)
            raise ctypes.WinError(ctypes.get_last_error())
        return handle

    def assign(self, job, pid):
        handle = self.kernel.OpenProcess(0x100 | 0x1, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            already = wintypes.BOOL()
            if self.kernel.IsProcessInJob(handle, job, ctypes.byref(already)) and already.value:
                return
            if not self.kernel.AssignProcessToJobObject(job, handle):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            self.kernel.CloseHandle(handle)

    def assign_tree(self, job, pid):
        self.assign(job, pid)
        created = self.created(pid); known = {pid}
        entries = self.entries()
        while True:
            children = [item for item in entries if item['ppid'] in known and item['pid'] not in known]
            if not children: break
            for item in children:
                stamp = self.created(item['pid'])
                if stamp is not None and created is not None and stamp >= created:
                    self.assign(job, item['pid']); known.add(item['pid'])
                entries.remove(item)

    def close_window(self, pid, title):
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        self.user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self.user.EnumWindows.argtypes = [callback_type, wintypes.LPARAM]
        @callback_type
        def visit(window, _):
            owner = wintypes.DWORD(); self.user.GetWindowThreadProcessId(window, ctypes.byref(owner))
            if owner.value == pid:
                text = ctypes.create_unicode_buffer(1024); self.user.GetWindowTextW(window, text, len(text))
                if text.value == title:
                    self.user.PostMessageW(window, 0x10, 0, 0)
            return True
        self.user.EnumWindows(visit, 0)


class ProcessJob:
    """GUI job lifetime, including venv redirectors and their native children."""
    def __init__(self):
        self.processes = WindowsProcesses()
        self.handle = self.processes.job()
        self.lock = threading.Lock()

    def attach(self, process):
        self.processes.assign_tree(self.handle, process.pid)

    def close(self):
        with self.lock:
            handle, self.handle = self.handle, None
        if handle:
            self.processes.kernel.CloseHandle(handle)


