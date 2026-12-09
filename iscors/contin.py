"""CONTIN on the iPSF kernel: batched inversion (GPU when available), per-curve runs over lambda,
and the 'looks like the real two-peak P(D)' signature used by the simulation controls."""
import math

import numpy as np

from . import ipsf_kernel as ik
from . import xpu

def invert_kernel_batch(G, K, lam=1e-4, g0_anchor=1.0, nugget=True, n_iter=20000, tol=1e-10):
    """ik.invert_kernel (CONTIN-style FISTA, tau=0 anchor, white nugget) for MANY curves at once.

    G: (B, k) curves on the same kernel K (k, M). Same algorithm and the same per-curve stopping rule as
    the loop over ik.invert_kernel, so the results agree to rounding; on the GPU when xpu.on_gpu().
    Returns P (B, M), nugget (B,)."""
    X = xpu.xp()
    G = np.atleast_2d(np.asarray(G, float)); K = np.asarray(K, float)
    B, M = G.shape[0], K.shape[1]
    Wt = np.ones(G.shape[1])
    use_nug = nugget and g0_anchor is not None
    if g0_anchor is not None:
        G = np.hstack([np.full((B, 1), g0_anchor), G])
        K = np.vstack([np.ones(M), K])
        Wt = np.r_[Wt.max() * 10.0, Wt]
    if use_nug:
        col = np.zeros((K.shape[0], 1)); col[0, 0] = 1.0
        K = np.hstack([K, col])
    A, b = K * Wt[:, None], G * Wt[None, :]
    N = K.shape[1]
    L = np.zeros((M - 2, N)); L[:, :M] = np.diff(np.eye(M), 2, axis=0)
    data_rows = A[1:] if g0_anchor is not None else A
    scale = np.linalg.norm(data_rows, 2) ** 2
    H = A.T @ A + lam * scale * (L.T @ L)
    f = b @ A                                                # (B, N) = (A^T b_i)^T
    step = 1.0 / np.linalg.norm(H, 2)
    Hx, fx = xpu.asxp(H), xpu.asxp(f)
    p0 = np.maximum(G[:, 0], 1e-3)[:, None] / N * np.ones((1, N))
    p = xpu.asxp(p0); y = p.copy()
    active = X.ones(B, bool)
    tk = 1.0
    for it in range(n_iter):
        p_new = X.maximum(y - step * (y @ Hx - fx), 0.0)
        t_new = 0.5 * (1 + math.sqrt(1 + 4 * tk * tk))
        y_new = p_new + ((tk - 1) / t_new) * (p_new - p)
        conv = X.linalg.norm(p_new - p, axis=1) <= tol * (X.linalg.norm(p, axis=1) + 1e-30)
        upd = active[:, None]
        p = X.where(upd, p_new, p)
        y = X.where(upd, y_new, y)
        active = active & ~conv
        tk = t_new
        if it % 64 == 63 and not bool(active.any()):
            break
    P = xpu.asnp(p)
    nug = P[:, M] if use_nug else np.zeros(B)
    return P[:, :M], nug


def contin_band(g, K, D_um, lams=(1e-4, 1e-3, 1e-2), win=None):
    """CONTIN on one band; returns runs with interior peaks and the two main (slow, fast) peaks."""
    runs = []
    win = win or (D_um[4], D_um[-5])
    for lam in lams:
        p, nug = ik.invert_kernel(g, K, lam=lam, return_nugget=True)
        s = ik.spectrum_summary(p, D_um)
        pk, ms = np.asarray(s['peak_D']), np.asarray(s['peak_mass'])
        w = (pk >= win[0]) & (pk <= win[1])
        pk, ms = pk[w], ms[w]
        if len(pk) >= 2:
            o = np.argsort(ms)[::-1][:2]
            (Dsl, msl), (Dfa, mfa) = sorted(zip(pk[o], ms[o]))
        elif len(pk) == 1:
            Dsl, Dfa, msl, mfa = pk[0], np.nan, ms[0], np.nan
        else:
            Dsl = Dfa = msl = mfa = np.nan
        runs.append(dict(lam=lam, p=p, white=nug, peaks=pk.tolist(), mass=ms.tolist(), slow=float(Dsl),
                         fast=float(Dfa), resid=float(np.sqrt(((K @ p - g) ** 2).mean()))))
    return runs


def contin_signature(runs, D_um, win=(0.09, 100.0)):
    """'Looks like the real data' (docs/subdiff_control_2026-12-08): 2 interior peaks in `win` at every
    lambda, positions stable within 0.3 dec, 10-60x apart, empty valley (<10% at lambda=1e-3), fast peak
    >= 20% of the two-peak mass. runs: as in subdiff_contin_control.contin()['runs']."""
    per = []
    for r in runs:
        if 's' in r:
            pk = np.asarray(r['s']['peak_D']); ms = np.asarray(r['s']['peak_mass'])
        else:                                   # subdiff_contin_control.run_one() format
            pk = np.asarray(r['peaks']); ms = np.asarray(r['peak_mass'])
        m = (pk >= win[0]) & (pk <= win[1])
        per.append((pk[m], ms[m]))
    two_all = all(len(p) == 2 for p, _ in per)
    stable = two_all and all(np.all(np.abs(np.log10(per[i][0]) - np.log10(per[0][0])) <= 0.3)
                             for i in range(len(per)))
    best = min(range(len(runs)), key=lambda i: runs[i]['resid'])
    pk, ms = per[best]
    lo = hi = ratio = share = valley = np.nan
    if len(pk) >= 2:
        o = np.argsort(ms)[::-1][:2]
        lo, hi = sorted(pk[o]); ratio = hi / lo
        m_lo, m_hi = ms[o][np.argsort(pk[o])]
        share = m_hi / (m_lo + m_hi)
        p = np.asarray(runs[min(1, len(runs) - 1)]['p'])
        i0, i1 = np.searchsorted(D_um, lo), np.searchsorted(D_um, hi)
        if i1 - i0 > 2:
            valley = p[i0:i1 + 1].min() / max(min(p[max(i0 - 1, 0):i0 + 2].max(), p[i1 - 1:i1 + 2].max()), 1e-30)
    ours = bool(two_all and stable and 10 <= ratio <= 60 and valley < 0.1 and share >= 0.2)
    return dict(ours=ours, two_all=two_all, stable=stable, slow=float(lo), fast=float(hi), ratio=float(ratio),
                fast_share=float(share), valley=float(valley), n_peaks=[len(p) for p, _ in per])

