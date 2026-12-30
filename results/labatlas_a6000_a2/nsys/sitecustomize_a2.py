# NVTX annotations for the separate LabAtlas profiling replay.
import sys

def _install():
    import importlib.abc
    import functools

    class Loader(importlib.abc.Loader):
        def __init__(self, loader):
            self.loader = loader
        def create_module(self, spec):
            return self.loader.create_module(spec)
        def exec_module(self, module):
            self.loader.exec_module(module)
            if getattr(module, "__name__", "") in ("simbench.runtime.worker", "__main__") and hasattr(module, "ProcessSession"):
                _annotate()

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

    # The worker is executed as __main__; wrap the trial/runtime objects when the bridge is loaded.
    original_spec = None
    import importlib.machinery as machinery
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


class _range:
    def __init__(self, name):
        self.name = name
        self.lib = None
    def __enter__(self):
        global _nvtx
        try:
            if _nvtx is None:
                import ctypes, ctypes.util, glob
                paths = []
                p = ctypes.util.find_library("nvToolsExt")
                if p:
                    paths.append(p)
                paths += glob.glob("/opt/nsys/**/libnvToolsExt*.so*", recursive=True)
                paths += glob.glob("/opt/nsys/target-linux-x64/**/libToolsInjection64.so", recursive=True)
                paths += ["/usr/lib/x86_64-linux-gnu/nsight-systems/target-linux-x64/libToolsInjection64.so"]
                for p in paths:
                    try:
                        lib = ctypes.CDLL(p)
                        lib.nvtxRangePushA.argtypes = [ctypes.c_char_p]
                        lib.nvtxRangePop.argtypes = []
                        _nvtx = lib
                        break
                    except (OSError, AttributeError):
                        pass
            self.lib = _nvtx
            if self.lib:
                self.lib.nvtxRangePushA(self.name.encode())
        except Exception:
            self.lib = None
        return self
    def __exit__(self, *a):
        if self.lib:
            try:
                self.lib.nvtxRangePop()
            except Exception:
                pass

_nvtx = None

class _Session:
    def __init__(self, session):
        object.__setattr__(self, "_session", session)
    def __getattr__(self, name):
        value = getattr(self._session, name)
        if name in ("step", "step_until", "observe", "reset", "kinematics", "evaluate", "close") and callable(value):
            def wrapped(*a, **kw):
                with _range("A2 Isaac Sim " + name):
                    return value(*a, **kw)
            return wrapped
        return value
    def __setattr__(self, name, value):
        setattr(self._session, name, value)

try:
    if len(sys.argv) > 0:
        _install()
except Exception:
    pass
