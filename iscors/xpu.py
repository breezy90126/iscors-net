"""Array backend: CuPy on a CUDA GPU, numpy otherwise (same API, same algorithms).

    from iscors import xpu
    xpu.info()            # 'GPU: Tesla T4 (15.0 GB), cupy 13.x'  or  'CPU (numpy)'
    xpu.set_gpu(False)    # force the CPU path (e.g. to compare)

Only the heavy array work goes through here (synthetic movies, preprocessing, band filters, drift
high-pass, ACF sums, batched CONTIN). Model fitting stays on the CPU (tiny arrays, many calls).
"""
import numpy as np

try:                                                   # pragma: no cover - needs a GPU
    import cupy as _cp
    _cp.cuda.runtime.getDeviceCount()
    import cupyx.scipy.ndimage as _cnd
    _HAVE_GPU = True
except Exception:                                      # no cupy or no device
    _cp = None
    _cnd = None
    _HAVE_GPU = False

_USE = _HAVE_GPU


def set_gpu(flag=True):
    global _USE
    _USE = bool(flag) and _HAVE_GPU
    return _USE


def on_gpu():
    return _USE


def xp():
    return _cp if _USE else np


def asxp(a, dtype=None):
    return (_cp.asarray(a, dtype=dtype) if _USE else np.asarray(a, dtype=dtype))


def asnp(a):
    if _USE and isinstance(a, _cp.ndarray):
        return _cp.asnumpy(a)
    return np.asarray(a)


def gaussian_filter(a, sigma):
    """scipy.ndimage.gaussian_filter semantics (mode='reflect', truncate=4) on either backend."""
    if _USE:
        return _cnd.gaussian_filter(a, sigma)
    try:
        from scipy.ndimage import gaussian_filter as g
    except Exception:                                  # no scipy (local tests): periodic FFT blur
        return _fft_blur(np.asarray(a), sigma)
    return g(a, sigma)


def _fft_blur(a, sigma):
    sig = np.broadcast_to(np.asarray(sigma, float), (a.ndim,))
    F = np.fft.fftn(a)
    for ax, s in enumerate(sig):
        if s > 0:
            k = 2 * np.pi * np.fft.fftfreq(a.shape[ax])
            sh = [1] * a.ndim; sh[ax] = -1
            F = F * np.exp(-0.5 * (s * k) ** 2).reshape(sh)
    return np.fft.ifftn(F).real.astype(a.dtype)


def rng(seed):
    return _cp.random.default_rng(seed) if _USE else np.random.default_rng(seed)


def free_mem():
    if _USE:
        _cp.get_default_memory_pool().free_all_blocks()


def info():
    if not _USE:
        return 'CPU (numpy)' + (' [GPU available but disabled]' if _HAVE_GPU else '')
    p = _cp.cuda.runtime.getDeviceProperties(0)
    name = p['name'].decode() if isinstance(p['name'], bytes) else p['name']
    return f"GPU: {name} ({p['totalGlobalMem'] / 1e9:.1f} GB), cupy {_cp.__version__}"
