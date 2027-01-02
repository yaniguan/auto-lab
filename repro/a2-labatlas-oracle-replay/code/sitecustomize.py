"""NVTX annotations for LabAtlas Isaac Sim profiling replay.

Fixes the NameError (name '_annotate' is not defined) that caused Nsight capture
to fail in the original A2 run: defines _annotate() cleanly and wraps NVTX
loading in defensive try/except blocks so profiling never crashes the worker.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import functools
import glob
import importlib.abc
import importlib.machinery as machinery
import sys

_nvtx = None
_nvtx_checked = False


def _load_nvtx():
    global _nvtx, _nvtx_checked
    if _nvtx_checked:
        return _nvtx
    _nvtx_checked = True
    paths = []
    lib_name = ctypes.util.find_library("nvToolsExt")
    if lib_name:
        paths.append(lib_name)
    paths += glob.glob("/opt/nsys/**/libnvToolsExt*.so*", recursive=True)
    paths += glob.glob("/opt/nsys/target-linux-x64/**/libToolsInjection64.so", recursive=True)
    paths += ["/usr/lib/x86_64-linux-gnu/nsight-systems/target-linux-x64/libToolsInjection64.so"]
    for p in paths:
        try:
            lib = ctypes.CDLL(p)
            lib.nvtxRangePushA.argtypes = [ctypes.c_char_p]
            lib.nvtxRangePop.argtypes = []
            _nvtx = lib
            return _nvtx
        except (OSError, AttributeError):
            continue
    return None


class _range:
    def __init__(self, name: str):
        self.name = name
        self._pushed = False

    def __enter__(self):
        lib = _load_nvtx()
        if lib is not None:
            try:
                lib.nvtxRangePushA(self.name.encode("utf-8"))
                self._pushed = True
            except Exception:
                self._pushed = False
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._pushed and _nvtx is not None:
            try:
                _nvtx.nvtxRangePop()
            except Exception:
                pass
        return False


class _Session:
    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr
        @functools.wraps(attr)
        def wrapped(*args, **kwargs):
            with _range(f"A2 session.{name}"):
                return attr(*args, **kwargs)
        return wrapped


def _annotate(module=None) -> None:
    """Wrap ProcessSession methods on simbench.runtime.worker if present."""
    if module is None:
        return
    cls = getattr(module, "ProcessSession", None)
    if cls is None or getattr(cls, "_a2_nvtx_patched", False):
        return
    for method_name in ("step", "reset", "run", "close"):
        orig = getattr(cls, method_name, None)
        if callable(orig):
            @functools.wraps(orig)
            def _make_wrapped(fn, mname):
                def _wrapped(self, *args, **kwargs):
                    with _range(f"A2 ProcessSession.{mname}"):
                        return fn(self, *args, **kwargs)
                return _wrapped
            try:
                setattr(cls, method_name, _make_wrapped(orig, method_name))
            except Exception:
                pass
    try:
        cls._a2_nvtx_patched = True
    except Exception:
        pass


def _install() -> None:
    class Loader(importlib.abc.Loader):
        def __init__(self, loader):
            self.loader = loader
        def create_module(self, spec):
            return self.loader.create_module(spec)
        def exec_module(self, module):
            self.loader.exec_module(module)
            if getattr(module, "__name__", "") in ("simbench.runtime.worker", "__main__") and hasattr(module, "ProcessSession"):
                _annotate(module)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != "simbench.runtime.worker":
                return None
            for f in sys.meta_path:
                if f is self:
                    continue
                try:
                    spec = f.find_spec(fullname, path, target)
                except (AttributeError, ImportError):
                    continue
                if spec and spec.loader and hasattr(spec.loader, "exec_module"):
                    spec.loader = Loader(spec.loader)
                    return spec
            return None

    sys.meta_path.insert(0, Finder())

    original_exec = machinery.SourceFileLoader.exec_module

    def exec_wrapper(self, module):
        result = original_exec(self, module)
        if hasattr(module, "create_session") and callable(getattr(module, "create_session")):
            original_create = module.create_session
            @functools.wraps(original_create)
            def create(*a, **kw):
                with _range("A2 Isaac Sim create session"):
                    session = original_create(*a, **kw)
                return _Session(session)
            try:
                module.create_session = create
            except Exception:
                pass
        return result

    machinery.SourceFileLoader.exec_module = exec_wrapper


try:
    _install()
except Exception:
    pass
