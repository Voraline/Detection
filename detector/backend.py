import numpy

try:
    import cupy
    cupy.cuda.runtime.getDeviceCount()
except Exception:
    cupy = None


def Require():
    if cupy is None:
        raise SystemExit("Training needs a CUDA GPU with CuPy. Use a T4 runtime, or: pip install cupy-cuda12x")


def Module(Array):
    return cupy.get_array_module(Array) if cupy else numpy


def Training():
    return cupy if cupy else numpy


def Host(Array):
    return Array.get() if cupy and isinstance(Array, cupy.ndarray) else Array
