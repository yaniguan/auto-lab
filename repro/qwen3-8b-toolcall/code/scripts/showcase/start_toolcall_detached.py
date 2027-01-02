#!/usr/bin/env python3
"""Start the tool-calling job fully detached, or adopt it if it already started."""
from __future__ import annotations

import fcntl
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get("TOOLCALL_JOB_HOME", str(ROOT.parent)))
PID = HOME / "job.pid"
LOG = HOME / "job.log"
MARKER = ROOT / "results" / "showcase" / "toolcall" / "stages" / "JOB_START"


def status() -> dict:
    pid = None
    alive = False
    try:
        pid = int(PID.read_text().strip())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b"\x00")
        alive = b"run_toolcall.sh" in cmd or b"start_toolcall_detached" in cmd
    except (OSError, ValueError):
        pass
    started = bool(alive or MARKER.exists())
    return {"pid": pid, "alive": alive, "job_start": MARKER.exists(), "started": started}


def detach() -> None:
    first = os.fork()
    if first > 0:
        os.waitpid(first, 0)
        return
    try:
        os.setsid()
        second = os.fork()
        if second > 0:
            os._exit(0)
        fd = os.open(os.devnull, os.O_RDONLY)
        out = os.open(LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 0)
        os.dup2(out, 1)
        os.dup2(out, 2)
        os.closerange(3, os.sysconf("SC_OPEN_MAX") if os.sysconf("SC_OPEN_MAX") > 0 else 65536)
        os.chdir(ROOT)
        tmp = PID.with_suffix(".tmp")
        tmp.write_text(str(os.getpid()))
        os.replace(tmp, PID)
        os.execv("/bin/bash", ["bash", "scripts/showcase/run_toolcall.sh"])
    except BaseException:
        os._exit(127)


def main() -> int:
    HOME.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "status":
        print(json.dumps(status()))
        return 0
    with (HOME / "job-start.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = status()
        if current["started"]:
            current["action"] = "adopted"
            print(json.dumps(current))
            return 0
        detach()
        for _ in range(50):
            current = status()
            if current["pid"] and (current["alive"] or current["job_start"]):
                break
            time.sleep(0.1)
        current["action"] = "started"
        print(json.dumps(current))
        return 0 if current["started"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
