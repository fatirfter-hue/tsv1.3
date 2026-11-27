from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HIDDEN_COMMANDS = {"webui"}


def command_schema(root: argparse.ArgumentParser) -> list[dict]:
    commands = root._subparsers._group_actions[0]
    helps = {action.dest: action.help for action in commands._choices_actions}
    schema = []
    for name, command in commands.choices.items():
        if name in HIDDEN_COMMANDS:
            continue
        options = []
        for action in command._actions:
            if not action.option_strings or action.dest == "help":
                continue
            if isinstance(action, argparse._StoreTrueAction):
                kind = "flag"
            elif isinstance(action, argparse._AppendAction) or action.nargs in ("*", "+"):
                kind = "list"
            elif action.choices:
                kind = "choice"
            else:
                kind = "text"
            default = action.default if action.default not in (None, argparse.SUPPRESS, [], False) else None
            options.append({"flag": action.option_strings[0], "dest": action.dest, "help": action.help or "", "kind": kind,
                            "required": action.required, "default": default, "choices": list(action.choices or [])})
        schema.append({"name": name, "help": helps.get(name, ""), "options": options})
    return schema


class Job:
    def __init__(self, number: int, argv: list[str], cwd: Path):
        self.number = number
        self.argv = argv
        self.lines: list[str] = []
        self.process_job = None
        if os.name == 'nt':
            from .windows_process import ProcessJob
            self.process_job = ProcessJob()
        try:
            self.process = subprocess.Popen([sys.executable, "-u", "-m", "opensv_train", *argv], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, encoding='utf-8', errors='replace', bufsize=1,
                                            env={**os.environ, "PYTHONUNBUFFERED": "1", 'PYTHONIOENCODING': 'utf-8'})
            if self.process_job: self.process_job.attach(self.process)
        except BaseException:
            if self.process_job: self.process_job.close()
            if hasattr(self,'process') and self.process.poll() is None: self.process.kill()
            raise
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        partial = ""
        while chunk := self.process.stdout.read(1):
            if chunk in "\r\n":
                if partial:
                    self.lines.append(partial)
                partial = ""
            else:
                partial += chunk
        if partial:
            self.lines.append(partial)
        self.process.wait()
        if self.process_job: self.process_job.close()

    def stop(self):
        if self.process_job: self.process_job.close()
        else: self.process.terminate()

    def summary(self) -> dict:
        code = self.process.poll()
        return {"id": self.number, "command": " ".join(["trainsv", *self.argv]), "status": "running" if code is None else "done" if code == 0 else f"failed ({code})"}


def build_argv(command: dict, values: dict) -> list[str]:
    argv = [command["name"]]
    for option in command["options"]:
        value = values.get(option["dest"])
        if option["kind"] == "flag":
            if value:
                argv.append(option["flag"])
        elif option["kind"] == "list":
            items = [item for item in (value or []) if item.strip()]
            if items and option["dest"] in ("voice", "config"):
                for item in items:
                    argv += [option["flag"], item]
            elif items:
                argv += [option["flag"], *items]
        elif value not in (None, ""):
            argv += [option["flag"], str(value)]
    return argv


def complete(prefix: str, cwd: Path) -> list[str]:
    path = Path(prefix).expanduser()
    base = path if prefix.endswith(os.sep) or not prefix else path.parent
    folder = base if base.is_absolute() else cwd / base
    stem = "" if prefix.endswith(os.sep) or not prefix else path.name
    try:
        entries = sorted(entry for entry in folder.iterdir() if entry.name.startswith(stem) and not entry.name.startswith("."))
    except OSError:
        return []
    shown = "" if str(base) == "." and not prefix.startswith("./") else str(base).rstrip(os.sep) + os.sep
    return [shown + entry.name + (os.sep if entry.is_dir() else "") for entry in entries[:200]]


def serve(host: str, port: int, open_browser: bool) -> None:
    from .__main__ import parser

    cwd = Path.cwd()
    schema = command_schema(parser())
    by_name = {command["name"]: command for command in schema}
    jobs: dict[int, Job] = {}
    numbers = itertools.count(1)
    page = (Path(__file__).parent / "webui.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, status=200, content_type="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                self.send(page, content_type="text/html; charset=utf-8")
            elif url.path == "/api/commands":
                self.send({"cwd": str(cwd), "commands": schema})
            elif url.path == "/api/jobs":
                self.send([job.summary() for job in reversed(jobs.values())])
            elif url.path.startswith("/api/jobs/") and (job := jobs.get(int(url.path.rsplit("/", 1)[1]))):
                since = int(query.get("since", ["0"])[0])
                self.send({**job.summary(), "lines": job.lines[since:], "next": len(job.lines)})
            elif url.path == "/api/complete":
                self.send(complete(query.get("path", [""])[0], cwd))
            else:
                self.send({"error": "not found"}, 404)

        def do_POST(self):
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self.send({"error": "cross-origin request refused"}, 403)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            url = urlparse(self.path)
            if url.path == "/api/run" and body.get("command") in by_name:
                job = Job(next(numbers), build_argv(by_name[body["command"]], body.get("values", {})), cwd)
                jobs[job.number] = job
                self.send(job.summary())
            elif url.path.startswith("/api/jobs/") and url.path.endswith("/stop") and (job := jobs.get(int(url.path.split("/")[3]))):
                job.stop()
                self.send(job.summary())
            else:
                self.send({"error": "bad request"}, 400)

    server = ThreadingHTTPServer((host, port), Handler)
    address = f"http://{host}:{server.server_address[1]}/"
    print(f"TrainSV web UI at {address} (Ctrl+C stops it; jobs it started are stopped too)", flush=True)
    if open_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in jobs.values():
            if job.process.poll() is None:
                job.process.terminate()
