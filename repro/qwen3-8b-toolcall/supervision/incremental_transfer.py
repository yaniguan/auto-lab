#!/usr/bin/env python3
"""Incremental, checksum-verified whole-file transfers over SSH."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shlex
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import time
import uuid
import zlib
from pathlib import Path

SPILL_ROOT = Path(os.environ.get("TOOLCALL_SPILL_DIR", "./work/supervisor/spill"))
MIN_FREE = 3 * 1024**3

REMOTE_CODE = r'''
import os, sys, json, stat, fnmatch, hashlib, zlib, struct, time, signal
from pathlib import PurePosixPath

EXCLUDE = ['optimizer*', 'rng_state*', 'trainer.pt', 'model.safetensors',
           '*/hf', '*/hf/*', 'hf', 'runs/showcase/gpu_smoke/*/hf']
ROOTS = ['results/showcase', 'runs/showcase', 'exports']

try:
    os.setsid()
except OSError:
    pass

def expired(signum, frame):
    os._exit(124)

signal.signal(signal.SIGALRM, expired)
def alive():
    signal.alarm(150)

out = sys.stdout.buffer
inp = sys.stdin.buffer

def send(obj):
    out.write(json.dumps(obj, separators=(',', ':')).encode() + b'\n')
    out.flush()

def excluded(p):
    if p == 'exports' or p.startswith('exports/'):
        # Preserve the complete final export, including full bf16 weights.
        return False
    return any(fnmatch.fnmatchcase(p, e) or
               ('/' not in e and fnmatch.fnmatchcase(os.path.basename(p), e))
               for e in EXCLUDE)

def digest(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
            alive()
    return h.hexdigest()

def scan(checksum):
    entries = {}
    def visit(p):
        if excluded(p):
            return
        try:
            s = os.lstat(p)
        except FileNotFoundError:
            return
        if stat.S_ISDIR(s.st_mode):
            entries[p] = {'type': 'dir', 'mode': stat.S_IMODE(s.st_mode)}
            try:
                names = sorted(os.listdir(p))
            except FileNotFoundError:
                return
            for name in names:
                visit(p + '/' + name)
        elif stat.S_ISREG(s.st_mode):
            e = {'type': 'file', 'size': s.st_size, 'mtime_ns': s.st_mtime_ns,
                 'mode': stat.S_IMODE(s.st_mode)}
            if checksum:
                try:
                    e['sha256'] = digest(p)
                except FileNotFoundError:
                    return
            entries[p] = e
        elif stat.S_ISLNK(s.st_mode):
            entries[p] = {'type': 'link', 'target': os.readlink(p)}
        else:
            raise RuntimeError('unsupported remote file type: ' + p)
    for root in ROOTS:
        visit(root)
    return entries

def transfer(req):
    p = req['path']
    try:
        f = open(p, 'rb')
    except FileNotFoundError:
        send({'type': 'missing', 'path': p})
        return
    with f:
        s = os.fstat(f.fileno())
        offset = int(req.get('offset', 0))
        if (offset < 0 or offset > s.st_size or req.get('size') != s.st_size
                or req.get('mtime_ns') != s.st_mtime_ns):
            offset = 0
        h = hashlib.sha256()
        remaining_prefix = offset
        while remaining_prefix:
            b = f.read(min(1024 * 1024, remaining_prefix))
            if not b:
                raise RuntimeError('file shortened while reading prefix: ' + p)
            remaining_prefix -= len(b)
            h.update(b)
            alive()
        send({'type': 'file', 'path': p, 'size': s.st_size, 'offset': offset,
              'mtime_ns': s.st_mtime_ns, 'mode': stat.S_IMODE(s.st_mode),
              'prefix_sha256': h.hexdigest() if offset else ''})
        remaining = s.st_size - offset
        while remaining:
            b = f.read(min(512 * 1024, remaining))
            if not b:
                raise RuntimeError('file shortened during transfer: ' + p)
            remaining -= len(b)
            h.update(b)
            c = zlib.compress(b, 1)
            payload = b'\x01' + c if len(c) < len(b) else b'\x00' + b
            out.write(struct.pack('!I', len(payload)))
            out.write(payload)
            alive()
        out.write(struct.pack('!I', 0))
        out.flush()
        after = os.fstat(f.fileno())
        try:
            current = os.lstat(p)
        except FileNotFoundError:
            current = None
        stable = (current is not None and current.st_ino == s.st_ino
                  and current.st_dev == s.st_dev
                  and after.st_size == s.st_size and current.st_size == s.st_size
                  and after.st_mtime_ns == s.st_mtime_ns
                  and current.st_mtime_ns == s.st_mtime_ns)
        appended = (current is not None and current.st_ino == s.st_ino
                    and current.st_dev == s.st_dev and current.st_size > s.st_size)
        send({'type': 'end', 'sha256': h.hexdigest(), 'stable': stable,
              'appended': appended})

def main():
    root = os.path.expanduser(sys.argv[2]) if len(sys.argv) > 2 else os.path.expanduser('~/showcase/code')
    os.chdir(root)
    while True:
        alive()
        line = inp.readline()
        if not line:
            return
        cmd = json.loads(line)
        if cmd.get('op') == 'scan':
            entries = scan(bool(cmd.get('checksum')))
            send({'type': 'manifest', 'entries': entries})
        elif cmd.get('op') == 'transfer':
            allowed = scan(False)
            for req in cmd['files']:
                alive()
                p = req['path']
                if p not in allowed:
                    send({'type': 'missing', 'path': p})
                    continue
                if allowed[p]['type'] != 'file':
                    raise RuntimeError('requested path is not a regular file: ' + p)
                transfer(req)
            send({'type': 'done'})
        elif cmd.get('op') == 'quit':
            send({'type': 'bye'})
            return
        else:
            raise RuntimeError('unknown transfer command')

if __name__ == '__main__':
    main()
'''


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def stop_group(p: subprocess.Popen, graceful: bool = True) -> None:
    """Stop and reap the transfer and every process in its process group."""
    def exists() -> bool:
        try:
            os.killpg(p.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    if graceful and p.poll() is None:
        try:
            if p.stdin and not p.stdin.closed:
                p.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            p.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
    if exists():
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        end = time.monotonic() + 2
        while time.monotonic() < end:
            p.poll()
            if not exists():
                break
            time.sleep(0.05)
        if exists():
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    for stream in (p.stdin, p.stdout, p.stderr):
        try:
            if stream and not stream.closed:
                stream.close()
        except OSError:
            pass


class Session:
    def __init__(self, command: list[str], timeout: float, idle: float = 90):
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.err, start_new_session=True)
        self.timeout = timeout
        self.idle = idle
        self.started = time.monotonic()
        self.last = self.started
        self.reason = ""
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self) -> None:
        while not self.closed.wait(0.5):
            now = time.monotonic()
            if now - self.started > self.timeout:
                self.reason = f"transfer timeout after {self.timeout:.0f}s"
            elif now - self.last > self.idle:
                self.reason = f"transfer stalled for {self.idle:.0f}s"
            if self.reason:
                try:
                    os.killpg(self.p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                return

    def read(self, n: int) -> bytes:
        parts = []
        remaining = n
        while remaining:
            b = self.p.stdout.read(remaining)
            if not b:
                raise EOFError(self.reason or "connection ended during transfer")
            parts.append(b)
            remaining -= len(b)
            self.last = time.monotonic()
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def receive(self) -> dict:
        line = self.p.stdout.readline()
        self.last = time.monotonic()
        if not line:
            raise EOFError(self.reason or "connection ended before response")
        return json.loads(line)

    def send(self, obj: dict) -> None:
        self.p.stdin.write(json.dumps(obj, separators=(",", ":")).encode() + b"\n")
        self.p.stdin.flush()

    def errors(self) -> str:
        self.err.flush()
        self.err.seek(0, os.SEEK_END)
        size = self.err.tell()
        self.err.seek(max(0, size - 4000))
        return self.err.read().decode("utf-8", "replace").strip()

    def close(self) -> None:
        self.closed.set()
        self.thread.join(timeout=2)
        stop_group(self.p)
        self.err.close()


def remote_command(root: str | None = None, token: str = "") -> list[str]:
    packed = base64.b64encode(zlib.compress(REMOTE_CODE.encode())).decode()
    boot = ("import base64,zlib; exec(compile(zlib.decompress(base64.b64decode("
            + repr(packed) + ")), 'showcase-transfer', 'exec'))")
    args = ["python3", "-u", "-c", boot, token]
    if root is not None:
        args.append(root)
    return args


def within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


class Sync:
    def __init__(self, st: dict, dest: Path, base: Path, run: Path, export_root: Path,
                 large_export_bytes: int, logger=print):
        self.st = st
        self.dest = dest
        self.base = base
        self.run = run
        self.alt = export_root / st["instance_id"]
        self.large = large_export_bytes
        self.logger = logger
        self.copied = 0
        self.bytes = 0
        self.spill = SPILL_ROOT / st["instance_id"]

    def free(self, p: Path) -> int:
        while not p.exists():
            p = p.parent
        return shutil.disk_usage(p).free

    def arrange_exports(self, entries: dict) -> None:
        total = sum(e.get("size", 0) for p, e in entries.items()
                    if p.startswith("exports/") and e["type"] == "file")
        local = self.dest / "exports"
        primary_free = self.free(self.dest)
        if self.alt.exists() or total > self.large or (total and primary_free < total + MIN_FREE):
            self.alt.parent.mkdir(parents=True, exist_ok=True)
            if local.exists():
                if not self.alt.exists():
                    if self.free(self.alt.parent) < sum(
                            p.stat().st_size for p in local.rglob("*") if p.is_file()) + MIN_FREE:
                        raise RuntimeError("not enough space on spill volume for exports")
                    shutil.move(str(local), str(self.alt))
                else:
                    # Keep both copies; do not overwrite an existing export.
                    raise RuntimeError(f"exports exist in both {local} and {self.alt}")
            self.alt.mkdir(parents=True, exist_ok=True)
            (self.dest / "EXPORT_PATH.txt").write_text(str(self.alt) + "\n")
            (self.run / "export_path.txt").write_text(str(self.alt) + "\n")

    @property
    def moved_exports(self) -> str:
        return str(self.alt) if self.alt.exists() else ""

    def path(self, rel: str) -> Path:
        parts = Path(rel).parts
        if (not parts or Path(rel).is_absolute() or ".." in parts
                or not (rel in ("results/showcase", "runs/showcase", "exports")
                        or rel.startswith(("results/showcase/", "runs/showcase/", "exports/")))):
            raise RuntimeError(f"invalid remote path: {rel!r}")
        if self.alt.exists() and (rel == "exports" or rel.startswith("exports/")):
            return self.alt if rel == "exports" else self.alt / rel[len("exports/"):]
        return self.dest / rel

    def spilled(self, p: Path) -> bool:
        return p.is_symlink() and within(p, self.spill)

    def matches(self, rel: str, e: dict) -> bool:
        p = self.path(rel)
        if e["type"] == "link":
            return p.is_symlink() and os.readlink(p) == e["target"]
        if e["type"] == "dir":
            return p.is_dir()
        try:
            if p.is_symlink() and not self.spilled(p):
                return False
            s = p.stat()
            if not p.is_file() or s.st_size != e["size"]:
                return False
            if "sha256" in e:
                return file_hash(p) == e["sha256"]
            # Previous tar pulls stored whole-second modification times.
            remote_sec = e["mtime_ns"] // 1_000_000_000
            local_sec = s.st_mtime_ns // 1_000_000_000
            if local_sec != remote_sec:
                return False
            if s.st_mtime_ns % 1_000_000_000 not in (0, e["mtime_ns"] % 1_000_000_000):
                return False
            return True
        except FileNotFoundError:
            return False

    def partial_paths(self, rel: str, size: int) -> tuple[Path, Path]:
        key = hashlib.sha256(rel.encode()).hexdigest()[:24]
        target = self.path(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        primary = target.parent / (".showcase-partial-" + key)
        spill_dir = self.spill
        secondary = spill_dir / (".showcase-partial-" + key)
        # Reuse an interrupted file wherever it was started.
        for candidate in (primary, secondary):
            if candidate.exists() and self.free(candidate.parent) >= size + 256 * 1024**2:
                return candidate, candidate.with_name(candidate.name + ".json")
        if self.free(target.parent) >= size + MIN_FREE:
            chosen = primary
        else:
            # If the primary destination itself is already on /, it was checked above.
            spill_dir.mkdir(parents=True, exist_ok=True)
            if self.free(spill_dir) < size + MIN_FREE:
                raise RuntimeError(
                    f"box disk low for {rel} ({size} bytes): "
                    f"destination {self.free(target.parent)/1024**3:.1f} GiB free, "
                    f"spill {self.free(spill_dir)/1024**3:.1f} GiB free")
            chosen = secondary
        return chosen, chosen.with_name(chosen.name + ".json")

    def plan(self, entries: dict) -> list[dict]:
        self.dest.mkdir(parents=True, exist_ok=True)
        self.arrange_exports(entries)
        requests = []
        for rel, e in entries.items():
            p = self.path(rel)
            if e["type"] == "dir":
                p.mkdir(parents=True, exist_ok=True)
            elif e["type"] == "link":
                if not self.matches(rel, e):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    self.install_link(p, e["target"])
            elif not self.matches(rel, e):
                requests.append(rel)

        def priority(rel: str):
            e = entries[rel]
            small = e["size"] <= 8 * 1024**2
            if small and rel.startswith("results/showcase/"):
                return (0, e["size"], rel)
            if small:
                return (1, e["size"], rel)
            if rel.startswith("exports/"):
                return (2, e["size"], rel)
            return (3, e["size"], rel)

        result = []
        for rel in sorted(requests, key=priority):
            e = entries[rel]
            part, meta = self.partial_paths(rel, e["size"])
            offset = 0
            try:
                m = json.loads(meta.read_text())
                if (part.exists() and m.get("path") == rel
                        and m.get("size") == e["size"]
                        and m.get("mtime_ns") == e["mtime_ns"]
                        and part.stat().st_size <= e["size"]):
                    offset = part.stat().st_size
            except (OSError, ValueError):
                pass
            result.append({"path": rel, "offset": offset, "size": e["size"],
                           "mtime_ns": e["mtime_ns"], "part": str(part)})
        return result

    def install_link(self, p: Path, target: str) -> None:
        tmp = p.with_name(".showcase-link-" + uuid.uuid4().hex)
        try:
            os.symlink(target, tmp)
            os.replace(tmp, p)
        finally:
            if tmp.is_symlink():
                tmp.unlink()

    def receive_cycle(self, session: Session, requests: list[dict], final: bool) -> list[str]:
        wire = [{k: v for k, v in r.items() if k != "part"} for r in requests]
        session.send({"op": "transfer", "files": wire})
        pending = {r["path"]: r for r in requests}
        unstable = []
        while True:
            msg = session.receive()
            if msg["type"] == "done":
                if pending:
                    raise RuntimeError(f"transfer ended with {len(pending)} files missing")
                return unstable
            rel = msg.get("path")
            if rel not in pending:
                raise RuntimeError(f"unexpected transfer response: {msg}")
            req = pending.pop(rel)
            if msg["type"] == "missing":
                unstable.append(rel)
                continue
            if msg["type"] != "file":
                raise RuntimeError(f"unexpected transfer message: {msg}")
            part = Path(req["part"])
            meta = part.with_name(part.name + ".json")
            offset = int(msg["offset"])
            size = int(msg["size"])
            h = hashlib.sha256()
            if offset:
                if offset != req["offset"] or not part.exists() or part.stat().st_size != offset:
                    raise RuntimeError(f"inconsistent resume offset for {rel}")
                with open(part, "rb") as f:
                    for b in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(b)
                if h.hexdigest() != msg["prefix_sha256"]:
                    part.unlink()
                    meta.unlink(missing_ok=True)
                    raise RuntimeError(f"partial file verification failed for {rel}; will restart this file")
            atomic_json(meta, {"path": rel, "size": size, "mtime_ns": msg["mtime_ns"]})
            received = offset
            with open(part, "ab" if offset else "wb") as f:
                while True:
                    n = struct.unpack("!I", session.read(4))[0]
                    if n == 0:
                        break
                    if n > 2 * 1024**2:
                        raise RuntimeError(f"invalid transfer frame for {rel}")
                    payload = session.read(n)
                    if payload[:1] == b"\x01":
                        b = zlib.decompress(payload[1:])
                    elif payload[:1] == b"\x00":
                        b = payload[1:]
                    else:
                        raise RuntimeError(f"invalid transfer encoding for {rel}")
                    if received + len(b) > size:
                        raise RuntimeError(f"excess data for {rel}")
                    f.write(b)
                    h.update(b)
                    received += len(b)
                    self.bytes += len(b)
                f.flush()
            end = session.receive()
            if end.get("type") != "end":
                raise RuntimeError(f"missing completion record for {rel}")
            if received != size or h.hexdigest() != end["sha256"]:
                part.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
                raise RuntimeError(f"checksum or size mismatch for {rel}")
            if not end["stable"] and (final or not end.get("appended")):
                part.unlink(missing_ok=True)
                meta.unlink(missing_ok=True)
                unstable.append(rel)
                continue
            os.chmod(part, msg["mode"] & 0o777)
            mtime = msg["mtime_ns"] if end["stable"] else 1_000_000_000
            os.utime(part, ns=(mtime, mtime))
            target = self.path(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            if within(part, self.spill):
                # Store the completed file on the spill directory and expose it at the usual path.
                key = hashlib.sha256(rel.encode()).hexdigest()[:24]
                stored = self.spill / "files" / key / Path(rel).name
                stored.parent.mkdir(parents=True, exist_ok=True)
                os.replace(part, stored)
                self.install_link(target, str(stored))
            else:
                os.replace(part, target)
            meta.unlink(missing_ok=True)
            self.copied += 1


def sync_results(st: dict, tag: str, *, dest: Path, base: Path, run: Path,
                 export_root: Path, large_export_bytes: int, ssh_options: list[str],
                 logger=print, test_command=None) -> tuple[bool, str]:
    final = tag.startswith("final")
    started = time.monotonic()
    total_timeout = 2400 if final else 600
    sync = Sync(st, dest, base, run, export_root, large_export_bytes, logger)
    failures = []
    attempts = 3
    for attempt in range(1, attempts + 1):
        remaining = total_timeout - (time.monotonic() - started)
        if remaining <= 0:
            break
        token = "showcase-transfer-" + uuid.uuid4().hex
        args = remote_command(token=token)
        ssh_base = ["ssh", *ssh_options, "-o", "ServerAliveInterval=15",
                    "-o", "ServerAliveCountMax=3", f"ubuntu@{st.get('ip')}"]
        command = test_command or [*ssh_base, shlex.join(args)]
        session = None
        success = False
        try:
            dest.mkdir(parents=True, exist_ok=True)
            session = Session(command, timeout=remaining)
            max_cycles = 4 if final else 2
            for cycle in range(max_cycles):
                session.send({"op": "scan", "checksum": final})
                manifest = session.receive()
                if manifest.get("type") != "manifest":
                    raise RuntimeError(f"invalid manifest response: {manifest}")
                entries = manifest["entries"]
                requests = sync.plan(entries)
                if not requests:
                    unstable = []
                    break
                unstable = sync.receive_cycle(session, requests, final)
                if not final:
                    break
                # Verify final files against a fresh checksummed remote manifest.
            else:
                # The last permitted cycle copied files; perform one verification scan.
                session.send({"op": "scan", "checksum": final})
                manifest = session.receive()
                if manifest.get("type") != "manifest":
                    raise RuntimeError("invalid final verification response")
                bad = [p for p, e in manifest["entries"].items() if not sync.matches(p, e)]
                if bad:
                    raise RuntimeError(f"{len(bad)} remote files not verified locally: {bad[:5]}")

            if final and unstable:
                raise RuntimeError(f"final files changed or disappeared: {unstable[:5]}")
            session.send({"op": "quit"})
            if session.receive().get("type") != "bye":
                raise RuntimeError("transfer did not close normally")
            rc = session.p.wait(timeout=15)
            if rc != 0:
                raise RuntimeError(f"ssh rc={rc}")
            success = True
            st["last_pull"] = time.time()
            st["last_pull_ok"] = True
            note = f"; large export stored at {sync.moved_exports}" if sync.moved_exports else ""
            if unstable:
                note += f"; {len(unstable)} changing files deferred to next periodic pull"
            return True, (f"incremental pull ({tag}) into {dest}: {sync.copied} files, "
                          f"{sync.bytes / 1024**2:.1f} MiB, {len(entries)} remote entries, "
                          f"{time.monotonic() - started:.1f}s"
                          + ("; SHA-256 verified" if final else "") + note)
        except Exception as e:  # noqa: BLE001
            detail = ""
            rc = None
            if session is not None:
                rc = session.p.poll()
                detail = session.errors()
                if session.reason:
                    detail = (detail + " " + session.reason).strip()
            failure = f"attempt {attempt}: {type(e).__name__}: {e}; ssh rc={rc}; stderr={detail or '(empty)'}"
            failures.append(failure)
            logger("incremental pull retry: " + failure)
        finally:
            if session is not None:
                rc_before = session.p.poll()
                session.close()
                if not success and test_command is None:
                    cleanup_remote(ssh_base, token, logger)
        if attempt < attempts:
            time.sleep(min(5 * attempt, 10))
    st["last_pull_ok"] = False
    return False, " | ".join(failures) or "incremental pull timed out"


def cleanup_remote(ssh_base: list[str], token: str, logger=print) -> None:
    """Terminate only the remote process belonging to this failed transfer."""
    script = r'''
import os, sys, signal
token = sys.argv[1].encode()
for name in os.listdir('/proc'):
 if not name.isdigit() or int(name) == os.getpid(): continue
 try:
  args = open('/proc/' + name + '/cmdline','rb').read().split(b'\0')
  if token in args and len(args)>1 and args[0].endswith(b'python3'):
   os.kill(int(name), signal.SIGTERM)
 except (OSError, ProcessLookupError): pass
'''
    p = None
    try:
        p = subprocess.Popen([*ssh_base, shlex.join(["python3", "-c", script, token])],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
        p.wait(timeout=15)
    except Exception as e:  # noqa: BLE001
        logger(f"remote transfer cleanup: {type(e).__name__}: {e}")
    finally:
        if p is not None:
            stop_group(p, graceful=False)
