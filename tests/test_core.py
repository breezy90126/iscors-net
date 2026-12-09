"""Numpy-only checks of the core (python -m pytest tests, or python tests/test_core.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from iscors import contin as ct  # noqa: E402
from iscors import ipsf_kernel as ik  # noqa: E402
from iscors import models as md  # noqa: E402

DT, PX, BIN = 2e-4, 42e-9, 2
Z = [z * 1e-9 for z in (-300, -150, 0, 150, 300)]
TAUS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)


def _spectrum(n_q2_bins=512):
    st = ik.scalar_ipsf_stack(Z, n_pix=256, pixel_size=PX, wavelength=660e-9, NA=1.49, n_medium=1.38,
                              geometry='transmission')
    return ik.ipsf_spectrum(st, PX, bin_factor=BIN, n_q2_bins=n_q2_bins)


def test_exchange_isf_matches_matrix_exponential():
    q2 = np.array([10., 80., 150.]); t = np.array([0, 1e-3, 1e-2, 0.1])
    F = md.isf(q2, t, dict(kind='exchange', Df=5, Db=0.05, kon=30, koff=20))
    for j, q in enumerate(q2):
        M = np.array([[-5 * q - 30, 20], [30, -0.05 * q - 20]]); p = np.array([20, 30]) / 50
        w, V = np.linalg.eig(M)
        for i, tt in enumerate(t):
            E = (V @ np.diag(np.exp(w * tt)) @ np.linalg.inv(V)).real
            assert abs(np.ones(2) @ E @ p - F[i, j]) < 1e-12


def test_pipe_matches_ipsf_kernel():
    q2, S = _spectrum()
    p = md.Pipe(TAUS, 3500, DT, q2, S, hp_W=1501)
    for D in (0.05, 0.26, 5.0, 50.0):
        k = ik.ipsf_kernel(TAUS, DT, q2, S, D=np.array([D * 1e-12]), T=3500, highpass_W=1501)[0][:, 0]
        assert np.abs(p.expected(dict(kind='brown', D=D)) - k).max() < 1e-5


def test_batched_contin_matches_single_and_recovers_two_peaks():
    q2, S = _spectrum()
    p = md.Pipe(TAUS, 3500, DT, q2, S, hp_W=1501)
    D_um = ik.d_grid(TAUS, DT, p.q2_eff_um * 1e12, n=60, pad=10.0) * 1e12
    K = p.kernel(D_um)
    g = 0.88 * p.expected(dict(kind='twopop', Ds=0.26, Df=5.0, f=0.4))
    P, nug = ct.invert_kernel_batch(np.array([g, 0.9 * g]), K, 1e-3)
    p1, n1 = ik.invert_kernel(g, K, lam=1e-3, return_nugget=True)
    assert np.abs(P[0] - p1).max() < 1e-9 and abs(nug[0] - n1) < 1e-9
    runs = ct.contin_band(g, K, D_um, (1e-4, 1e-3, 1e-2), win=(0.09, 100.0))
    sl, fa = runs[1]['slow'], runs[1]['fast']
    assert 0.15 < sl < 0.45 and 3 < fa < 8


def test_twopop_fit_recovers_truth():
    q2, S = _spectrum()
    p = md.Pipe(TAUS, 3500, DT, q2, S, hp_W=1501)
    g = 0.85 * p.expected(dict(kind='twopop', Ds=0.3, Df=6.0, f=0.35))
    f = md.fit_model('twopop', [p], [g], [np.full(len(g), 2e-3)])
    m = f['model']
    assert abs(np.log10(m['Ds'] / 0.3)) < 0.02 and abs(np.log10(m['Df'] / 6.0)) < 0.02 and abs(m['f'] - 0.35) < 0.01


if __name__ == '__main__':
    for k, fn in list(globals().items()):
        if k.startswith('test_'):
            fn(); print('ok', k)
