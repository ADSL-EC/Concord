"""CPU scheduling proxy for native ECCheck correctness tests only."""
import contextlib, importlib.util, sys, time, types
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]

def load_source(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

class CPUStream:
    def wait_event(self, event):
        pass

    def wait_stream(self, stream):
        pass

    def synchronize(self):
        pass

class CPUEvent:
    def record(self, stream=None):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, event):
        return 0.0

class TorchCPUProxy:
    """Only replaces CUDA scheduling/allocation, not tensors or collectives."""
    def __init__(self):
        self.cuda = types.SimpleNamespace(
            Stream=lambda **kwargs: CPUStream(), Event=lambda **kwargs: CPUEvent(),
            current_device=lambda: 0, current_stream=lambda: CPUStream(),
            stream=lambda stream: contextlib.nullcontext(),
            device=lambda device: contextlib.nullcontext(), is_available=lambda: False,
        )

    def __getattr__(self, name):
        return getattr(torch, name)

    def zeros(self, *args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return torch.zeros(*args, **kwargs)
