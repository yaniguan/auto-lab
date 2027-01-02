"""Proposal Plane: the proposer-facing API. Emits ProposalPackets, receives SafetyVerdicts.

Nothing in this module holds or can return a HAL controller, a transport, a
signing key, a Governance object, or an Actuation object. It imports only the
standard library and ``autolab.planes.contracts``.

Two ways to host a proposer (the reasoning model wrapper, "YLM"):

``ProposalChannel`` / ``ProposalClient`` (in-process)
    The channel wraps a single ``bytes -> bytes`` callable supplied by the trusted
    runtime. Packets cross as canonical JSON bytes and verdicts come back as JSON
    bytes, so the only types the proposer ever sees are ``ProposalPacket`` and
    ``SafetyVerdict``. In-process Python cannot stop deliberate introspection (for
    example walking closure cells), so this mode is an API boundary, not a
    security boundary.

``SandboxedProposerRunner`` (separate process, the enforced boundary)
    Runs proposer code in a fresh ``python -I -S`` subprocess with:

    - an allowlisted environment (``PATH`` and locale only), so no credential or
      key in the parent environment is visible;
    - a fresh temporary working directory;
    - bare package shells for ``autolab`` and ``autolab.planes`` so only the
      standard-library contract modules load (``autolab/__init__.py`` imports the
      HAL and is never executed);
    - a ``sys.meta_path`` guard and a ``sys.addaudithook`` hook (which cannot be
      removed once installed) that deny importing ``autolab.hardware``, the HAL
      shim, Governance/Actuation/signing/binding modules, the pre-hardware decoder,
      Opentrons, and network clients; deny socket creation, subprocesses, ``os.system``,
      ``exec*``/``spawn``/``fork``, ``ctypes``; and deny opening denied paths
      (privileged sources, configured key files, ``/dev`` devices).

    The only channel back is one JSON document on the original stdout carrying
    serialized packets, which the parent re-validates with ``ProposalPacket.from_dict``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from .contracts import ContractViolation, ProposalPacket, SafetyVerdict

_PLANES_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PLANES_DIR.parent.parent

# Module prefixes a proposer may never import (checked by name; a prefix also covers submodules).
BLOCKED_MODULE_PREFIXES: tuple[str, ...] = (
    "autolab.hardware",
    "autolab.hal",
    "autolab.planes._replay_store",
    "autolab.planes.actuation",
    "autolab.planes.governance",
    "autolab.planes.hal_binding",
    "autolab.planes.runtime",
    "autolab.planes.signing",
    "autolab.prehardware_safety_decoder",
    "autolab.rehearsal.gate.mcp_gate",
    "autolab.rehearsal.gate.safety_kernel",
    "opentrons",
    "cryptography",
    "ctypes",
    "_ctypes",
    "http.client",
    "urllib.request",
    "ssl",
    "_ssl",
    "requests",
    "httpx",
    "serial",
    "usb",
    "multiprocessing",
    "subprocess",
    "_posixsubprocess",
    "_winapi",
)

# Audit events denied inside the sandbox.
BLOCKED_AUDIT_EVENTS: tuple[str, ...] = (
    "socket.__new__",
    "socket.connect",
    "socket.bind",
    "socket.getaddrinfo",
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.fork",
    "os.forkpty",
    "os.startfile",
    "ctypes.dlopen",
    "ctypes.dlsym",
    "ctypes.cdata",
    "pty.spawn",
    "gc.get_objects",
    "sys._current_frames",
)


def _privileged_paths() -> list[str]:
    return [
        str(_REPO_ROOT / "autolab" / "hardware"),
        str(_REPO_ROOT / "autolab" / "hal.py"),
        str(_REPO_ROOT / "autolab" / "prehardware_safety_decoder.py"),
        str(_REPO_ROOT / "autolab" / "rehearsal" / "gate" / "mcp_gate.py"),
        str(_REPO_ROOT / "autolab" / "rehearsal" / "gate" / "safety_kernel.py"),
        str(_PLANES_DIR / "_replay_store.py"),
        str(_PLANES_DIR / "actuation.py"),
        str(_PLANES_DIR / "governance.py"),
        str(_PLANES_DIR / "hal_binding.py"),
        str(_PLANES_DIR / "runtime.py"),
        str(_PLANES_DIR / "signing.py"),
    ]


# ---------------------------------------------------------------------------
# In-process channel
# ---------------------------------------------------------------------------


class ProposalChannel:
    """Submit ``ProposalPacket`` objects and receive ``SafetyVerdict`` objects, over bytes only."""

    __slots__ = ("__submit_wire",)

    def __init__(self, submit_wire: Callable[[bytes], bytes]) -> None:
        if not callable(submit_wire):
            raise TypeError("submit_wire must be callable")
        self.__submit_wire = submit_wire

    def submit(self, packet: ProposalPacket) -> SafetyVerdict:
        if type(packet) is not ProposalPacket:
            raise TypeError(f"ProposalChannel.submit accepts only ProposalPacket, got {type(packet).__name__}")
        try:
            raw = self.__submit_wire(packet.to_wire())
            if type(raw) is not bytes:
                raise ContractViolation("wrong_type", f"channel returned {type(raw).__name__}")
            return SafetyVerdict.from_dict(json.loads(raw.decode("utf-8")))
        except Exception as exc:
            return SafetyVerdict.deny(
                packet.proposal_id, packet.protocol_sha256, "channel", ("channel.invalid_response",),
                f"{type(exc).__name__}: {exc}",
            )

    def __repr__(self) -> str:
        return "ProposalChannel(<wire>)"


class ProposalClient:
    """Convenience wrapper a model-facing adapter uses: build a packet, submit it, get a verdict."""

    __slots__ = ("__channel", "__proposer_id", "__partition_key", "__counter", "__clock")

    def __init__(
        self,
        channel: ProposalChannel,
        *,
        proposer_id: str,
        partition_key: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if type(channel) is not ProposalChannel:
            raise TypeError("ProposalClient requires a ProposalChannel")
        self.__channel = channel
        self.__proposer_id = proposer_id
        self.__partition_key = partition_key
        self.__counter = 0
        self.__clock = clock

    @property
    def proposer_id(self) -> str:
        return self.__proposer_id

    @property
    def partition_key(self) -> str:
        return self.__partition_key

    def build(
        self,
        protocol: Any,
        *,
        stated_mechanism: str,
        reversibility: str = "irreversible",
        solver_receipts: Sequence[Mapping[str, Any]] = (),
        proposal_id: str | None = None,
    ) -> ProposalPacket:
        self.__counter += 1
        pid = proposal_id or f"{self.__proposer_id}-{self.__counter}-{secrets.token_hex(4)}"
        return ProposalPacket.build(
            proposal_id=pid,
            partition_key=self.__partition_key,
            protocol=protocol,
            stated_mechanism=stated_mechanism,
            proposer_id=self.__proposer_id,
            created_at=float(self.__clock()),
            reversibility=reversibility,
            solver_receipts=tuple(solver_receipts),
        )

    def propose(self, protocol: Any, **kwargs: Any) -> SafetyVerdict:
        return self.__channel.submit(self.build(protocol, **kwargs))

    def submit(self, packet: ProposalPacket) -> SafetyVerdict:
        return self.__channel.submit(packet)


# ---------------------------------------------------------------------------
# Sandboxed proposer runner
# ---------------------------------------------------------------------------

# Executed with ``python -I -S -c``. Reads one JSON config line from stdin.
_SANDBOX_BOOTSTRAP = r'''
def _run_sandbox():
    import json, os, sys, types

    cfg = json.loads(sys.stdin.readline())
    result_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    # Snapshot immutable policy and C-level stdlib functions in closure cells before
    # registering hooks so mutating __main__, builtins, os, or posixpath cannot weaken them.
    blocked = tuple(cfg["blocked_modules"])
    events = frozenset(cfg["blocked_events"])
    deny_real = tuple(os.path.realpath(p) for p in cfg["deny_paths"])
    deny_abs = tuple(os.path.normpath(os.path.abspath(p)) for p in cfg["deny_paths"])
    deny_all = tuple(dict.fromkeys(deny_real + deny_abs))
    dev_ok = frozenset(("/dev/null", "/dev/urandom", "/dev/random"))

    _is_posix = os.name != "nt"
    _getcwd = os.getcwd
    _lstat = os.lstat
    _stat = os.stat
    _readlink = os.readlink if hasattr(os, "readlink") else None
    _fallback_realpath = os.path.realpath
    _fallback_abspath = os.path.abspath
    _fallback_normpath = os.path.normpath
    _fallback_isabs = os.path.isabs
    _fallback_isdir = os.path.isdir
    _fsenc = sys.getfilesystemencoding()
    _bytes_decode = bytes.decode
    _sep = os.sep
    _isinstance = isinstance
    _type = type
    _int = int
    _str = str
    _bytes = bytes
    _any = any
    _len = len
    _os_error = OSError
    _type_error = TypeError
    _runtime_error = RuntimeError
    _os_write = os.write
    _os_close = os.close
    _json_dumps = json.dumps

    class SandboxViolation(PermissionError):
        pass

    class SandboxImportBlocked(ImportError):
        pass

    def _install(
        _blocked=blocked,
        _events=events,
        _deny_all=deny_all,
        _dev_ok=dev_ok,
    ):
        _fs_two_path = frozenset((
            "os.link",
            "os.rename",
            "os.symlink",
            "shutil.copyfile",
            "shutil.copymode",
            "shutil.copystat",
            "shutil.copytree",
            "shutil.move",
        ))
        _fs_one_path = frozenset((
            "os.remove",
            "os.rmdir",
            "os.mkdir",
            "os.chmod",
            "os.chown",
            "os.chflags",
            "os.truncate",
            "os.utime",
            "os.chdir",
            "os.listdir",
            "os.scandir",
            "os.setxattr",
            "os.removexattr",
            "os.listxattr",
            "shutil.rmtree",
            "shutil.chown",
            "shutil.make_archive",
            "shutil.unpack_archive",
            "glob.glob",
            "glob.glob/2",
        ))
        _dir_fd_map = {
            "os.link": 2,
            "os.rename": 2,
            "os.symlink": 2,
            "os.remove": 1,
            "os.rmdir": 1,
            "os.mkdir": 2,
            "os.chmod": 2,
            "os.chown": 3,
            "os.utime": 3,
            "shutil.rmtree": 1,
        }

        def _blocked_name(name):
            return _any(name == b or name.startswith(b + ".") for b in _blocked)

        def _decode_path(p):
            tp = _type(p)
            if tp is _str:
                return p
            if tp is _bytes:
                return _bytes_decode(p, _fsenc, "surrogateescape")
            raise _type_error("non-canonical path type")

        def _is_abs_path(ps):
            if _is_posix:
                return ps.startswith(_sep)
            return _fallback_isabs(ps)

        def _pure_normpath(ps):
            if not _is_posix:
                return _fallback_normpath(_fallback_abspath(ps))
            if not ps.startswith(_sep):
                ps = _getcwd() + _sep + ps
            parts = []
            for seg in ps.split(_sep):
                if not seg or seg == ".":
                    continue
                if seg == "..":
                    if parts:
                        parts.pop()
                else:
                    parts.append(seg)
            return _sep + _sep.join(parts)

        def _pure_realpath(ps):
            if not _is_posix or _readlink is None:
                return _fallback_realpath(ps)
            if not ps.startswith(_sep):
                ps = _getcwd() + _sep + ps
            seen = {}

            def _join_real(base, rest):
                while rest:
                    idx = rest.find(_sep)
                    if idx < 0:
                        name, rest = rest, ""
                    else:
                        name, rest = rest[:idx], rest[idx + 1:]
                    if not name or name == ".":
                        continue
                    if name == "..":
                        slash = base.rfind(_sep)
                        base = base[:slash] if slash > 0 else _sep
                        continue
                    newpath = _sep + name if base == _sep else base + _sep + name
                    try:
                        st = _lstat(newpath)
                    except _os_error:
                        base = newpath
                        continue
                    if (st.st_mode & 0o170000) == 0o120000:
                        if newpath in seen:
                            target = seen[newpath]
                            if target is None:
                                raise _runtime_error("symlink loop")
                            base = target
                            continue
                        seen[newpath] = None
                        target = _readlink(newpath)
                        if target.startswith(_sep):
                            resolved = _join_real(_sep, target.lstrip(_sep))
                        else:
                            resolved = _join_real(base, target)
                        seen[newpath] = resolved
                        base = resolved
                    else:
                        base = newpath
                return base

            return _join_real(_sep, ps.lstrip(_sep))

        def _pure_isdir(ps):
            if not _is_posix:
                return _fallback_isdir(ps)
            try:
                st = _stat(ps)
            except _os_error:
                return False
            return (st.st_mode & 0o170000) == 0o040000

        def _pure_dirname(ps):
            slash = ps.rfind(_sep)
            if slash < 0:
                return ""
            return ps[:slash] if slash > 0 else _sep

        def _matches_denied(path_str):
            if path_str.startswith("/dev/") and path_str not in _dev_ok:
                return True
            return _any(path_str == d or path_str.startswith(d + _sep) for d in _deny_all)

        def _denied_path(p):
            if _isinstance(p, _int):
                return True
            try:
                ps = _decode_path(p)
                np = _pure_normpath(ps)
            except Exception:
                return True
            if _matches_denied(np):
                return True
            try:
                rp = _pure_realpath(ps)
            except Exception:
                return True
            return _matches_denied(rp)

        def _has_dir_fd(fd_args):
            for a in fd_args:
                if _type(a) is _int and a >= 0:
                    return True
            return False

        def _audit(event, args):
            if event in _events or event.startswith("os.exec") or event.startswith("os.spawn"):
                raise SandboxViolation(f"sandbox: {event} is not permitted")
            if event == "import" and args and _type(args[0]) is _str and _blocked_name(args[0]):
                raise SandboxImportBlocked(f"sandbox: import of {args[0]} is not permitted")
            if event == "open":
                if not args or _isinstance(args[0], _int):
                    raise SandboxViolation("sandbox: open by file descriptor is not permitted")
                # Raw os.open/posix.open emits mode=None and is the open() path accepting dir_fd.
                # Deny relative paths (which resolve against dir_fd) and directory opens (which obtain a dir_fd).
                if _len(args) >= 2 and args[1] is None:
                    try:
                        ps = _decode_path(args[0])
                        rp = _pure_realpath(ps)
                    except Exception:
                        raise SandboxViolation(f"sandbox: open of {args[0]!r} is not permitted") from None
                    if not _is_abs_path(ps) or _pure_isdir(rp):
                        raise SandboxViolation(
                            f"sandbox: os.open of relative path or directory {args[0]!r} is not permitted"
                        )
                if _denied_path(args[0]):
                    raise SandboxViolation(f"sandbox: open of {args[0]!r} is not permitted")
                return
            fd_idx = _dir_fd_map.get(event)
            if fd_idx is not None and _len(args) > fd_idx and _has_dir_fd(args[fd_idx:]):
                raise SandboxViolation(f"sandbox: {event} with dir_fd is not permitted")
            if event in _fs_two_path:
                if args and _denied_path(args[0]):
                    raise SandboxViolation(f"sandbox: {event} on {args[0]!r} is not permitted")
                if _len(args) >= 2 and _denied_path(args[1]):
                    raise SandboxViolation(f"sandbox: {event} on {args[1]!r} is not permitted")
                if event == "os.symlink" and _len(args) >= 2:
                    try:
                        src_s = _decode_path(args[0])
                        dst_s = _decode_path(args[1])
                        if not _is_abs_path(src_s):
                            base_dir = _pure_dirname(_pure_realpath(dst_s))
                            rel_target = base_dir + _sep + src_s if base_dir else src_s
                            if _denied_path(rel_target):
                                raise SandboxViolation(f"sandbox: {event} target {args[0]!r} is not permitted")
                    except SandboxViolation:
                        raise
                    except Exception:
                        raise SandboxViolation(f"sandbox: {event} is not permitted") from None
                return
            if event in _fs_one_path:
                if args:
                    target = "." if (args[0] is None and event in ("os.listdir", "os.scandir")) else args[0]
                    if _isinstance(target, _int) or _denied_path(target):
                        raise SandboxViolation(f"sandbox: {event} on {args[0]!r} is not permitted")
                if event == "shutil.make_archive":
                    for extra in args[2:4]:
                        if extra is not None and _denied_path(extra):
                            raise SandboxViolation(f"sandbox: {event} on {extra!r} is not permitted")
                elif event == "shutil.unpack_archive" and _len(args) >= 2 and args[1] is not None:
                    if _denied_path(args[1]):
                        raise SandboxViolation(f"sandbox: {event} on {args[1]!r} is not permitted")

        class _Guard:
            def find_spec(self, name, path=None, target=None):
                if _blocked_name(name):
                    raise SandboxImportBlocked(f"sandbox: import of {name} is not permitted")
                return None

        sys.meta_path.insert(0, _Guard())
        sys.addaudithook(_audit)
        return _blocked_name, SandboxViolation

    root = cfg["repo_root"]
    for name, rel in (("autolab", "autolab"), ("autolab.planes", os.path.join("autolab", "planes"))):
        shell = types.ModuleType(name)
        shell.__path__ = [os.path.join(root, rel)]
        shell.__package__ = name
        sys.modules[name] = shell
    sys.modules["autolab"].planes = sys.modules["autolab.planes"]
    sys.path[:] = [p for p in sys.path if p and os.path.realpath(p) != os.path.realpath(root)]
    _check_blocked, _SandboxViolation = _install()
    for name in list(sys.modules):
        if _check_blocked(name):
            del sys.modules[name]
    try:
        import resource
        cpu = int(cfg["cpu_seconds"])
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    except Exception:
        pass

    from autolab.planes.contracts import ProposalPacket

    source = cfg["source"]
    filename = cfg["filename"]
    entry_name = cfg["entry"]
    request = cfg["request"]
    del cfg

    # Scrub __main__ globals so no bootstrap state, policy tables, or result_fd are reachable.
    main_dict = sys.modules["__main__"].__dict__
    for k in list(main_dict):
        if k not in ("__name__", "__doc__", "__package__", "__loader__", "__spec__", "__builtins__"):
            main_dict.pop(k, None)
    del main_dict

    def _emit(doc):
        payload = _json_dumps(doc, sort_keys=True).encode("utf-8")
        view = memoryview(payload)
        sent = 0
        while sent < _len(payload):
            n = _os_write(result_fd, view[sent:])
            if n <= 0:
                break
            sent += n
        _os_close(result_fd)

    try:
        mod = types.ModuleType("proposer")
        mod.__dict__["__builtins__"] = __builtins__
        code = compile(source, filename, "exec")
        exec(code, mod.__dict__)
        entry = mod.__dict__.get(entry_name)
        if not callable(entry):
            raise LookupError(f"proposer entry {entry_name!r} is not defined")
        produced = entry(request)
        packets = []
        for item in list(produced or ()):
            if type(item) is ProposalPacket:
                packets.append(item.to_dict())
            elif type(item) is dict:
                packets.append(ProposalPacket.from_dict(item).to_dict())
            else:
                raise TypeError(f"proposer returned {type(item).__name__}, expected ProposalPacket")
        loaded = sorted(n for n in sys.modules if _check_blocked(n))
        if loaded:
            raise _SandboxViolation(f"sandbox: blocked modules present {loaded}")
        _emit({"ok": True, "packets": packets})
    except BaseException as exc:
        _emit({"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:2000]})


_run_sandbox()
'''


@dataclass(frozen=True, slots=True)
class SandboxRunResult:
    ok: bool
    packets: tuple[ProposalPacket, ...]
    error_type: str | None
    error: str | None
    returncode: int
    stderr_tail: str


class SandboxedProposerRunner:
    """Run proposer code in an isolated subprocess; only serialized ProposalPackets come back.

    ``source`` is Python source defining ``entry(request: dict) -> list[ProposalPacket | dict]``.
    Inside the sandbox, ``from autolab.planes.contracts import ProposalPacket`` works;
    hardware, signing, Governance, and Actuation modules do not.
    """

    __slots__ = ("_source", "_filename", "_entry", "_timeout_s", "_deny_paths", "_blocked", "_python")

    def __init__(
        self,
        source: str,
        *,
        entry: str = "propose",
        filename: str = "<proposer>",
        timeout_s: float = 30.0,
        deny_read_paths: Sequence[str | os.PathLike[str]] = (),
        extra_blocked_modules: Sequence[str] = (),
        python_executable: str | None = None,
    ) -> None:
        if type(source) is not str:
            raise TypeError("source must be Python source text")
        self._source = source
        self._filename = filename
        self._entry = entry
        self._timeout_s = float(timeout_s)
        self._deny_paths = tuple(_privileged_paths()) + tuple(str(Path(p)) for p in deny_read_paths)
        self._blocked = BLOCKED_MODULE_PREFIXES + tuple(extra_blocked_modules)
        self._python = python_executable or sys.executable

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], **kwargs: Any) -> "SandboxedProposerRunner":
        p = Path(path)
        return cls(p.read_text(encoding="utf-8"), filename=str(p), **kwargs)

    def run(self, request: Mapping[str, Any] | None = None) -> SandboxRunResult:
        # Imported here so this module stays importable inside the sandbox, where
        # process-spawning modules are blocked.
        import subprocess
        import tempfile

        cfg = {
            "repo_root": str(_REPO_ROOT),
            "source": self._source,
            "filename": self._filename,
            "entry": self._entry,
            "request": dict(request or {}),
            "blocked_modules": list(self._blocked),
            "blocked_events": list(BLOCKED_AUDIT_EVENTS),
            "deny_paths": list(self._deny_paths),
            "cpu_seconds": max(1, int(self._timeout_s) + 1),
        }
        env = {"PATH": os.defpath, "LC_ALL": "C.UTF-8", "LANG": "C.UTF-8"}
        with tempfile.TemporaryDirectory(prefix="autolab-proposer-") as workdir:
            try:
                proc = subprocess.run(
                    [self._python, "-I", "-S", "-c", _SANDBOX_BOOTSTRAP],
                    input=json.dumps(cfg) + "\n",
                    capture_output=True,
                    text=True,
                    timeout=self._timeout_s,
                    env=env,
                    cwd=workdir,
                    start_new_session=True,
                )
            except subprocess.TimeoutExpired as exc:
                return SandboxRunResult(False, (), "TimeoutExpired", str(exc), -1, "")
        tail = (proc.stderr or "")[-4000:]
        try:
            doc = json.loads(proc.stdout) if proc.stdout.strip() else None
        except ValueError:
            doc = None
        if type(doc) is not dict:
            return SandboxRunResult(False, (), "NoResult", "sandbox produced no result document", proc.returncode, tail)
        if not doc.get("ok"):
            return SandboxRunResult(
                False, (), str(doc.get("error_type")), str(doc.get("error")), proc.returncode, tail
            )
        try:
            packets = tuple(ProposalPacket.from_dict(p) for p in doc.get("packets", []))
        except (ContractViolation, TypeError) as exc:
            return SandboxRunResult(False, (), type(exc).__name__, str(exc), proc.returncode, tail)
        return SandboxRunResult(True, packets, None, None, proc.returncode, tail)

    def run_and_submit(
        self, channel: ProposalChannel, request: Mapping[str, Any] | None = None
    ) -> tuple[SandboxRunResult, tuple[SafetyVerdict, ...]]:
        """Run the proposer, then submit every returned packet through ``channel``."""
        result = self.run(request)
        if not result.ok:
            return result, ()
        return result, tuple(channel.submit(p) for p in result.packets)


__all__ = [
    "BLOCKED_AUDIT_EVENTS",
    "BLOCKED_MODULE_PREFIXES",
    "ProposalChannel",
    "ProposalClient",
    "SandboxRunResult",
    "SandboxedProposerRunner",
]
