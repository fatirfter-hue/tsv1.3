"""Atomic metadata updates that tolerate short Windows reader/antivirus locks."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time


def retry_file_operation(operation):
    for attempt in range(50):
        try:
            return operation()
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(min(.01 * (attempt + 1), .1))


def atomic_json(path, value):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name+'.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())
        retry_file_operation(lambda: os.replace(temporary, path))
    finally:
        if temporary is not None:
            retry_file_operation(lambda: temporary.unlink(missing_ok=True))
