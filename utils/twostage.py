"""Two-stage-decay models for the fast/slow P(D) of iPSF-kernel CONTIN, and the q-dependence test.

Why (2026-12-09)
----------------
CONTIN on the iPSF kernel gives two peaks (fast ~5, slow ~0.26 um^2/s after drift removal).
docs/subdiff_control_2026-12-08 showed that ONE fBm-type subdiffusion does not reproduce that
signature. Other single-species processes also give a two-stage G(tau) and must be checked:

  * confined (caged) diffusion  : fast in-cage relaxation + slow escape
  * binding/unbinding exchange   : free (D_f) <-> bound (D_b) with rates k_on, k_off
  * fBm subdiffusion             : (re-run here, matched to the data)
  * two independent populations  : the hypothesis

They differ in how the decay rates scale with the scattering vector q:

  model          intermediate scattering function F(q, t)                    rate scaling
  -------------  ----------------------------------------------------------  ------------------------------
  two pops       f e^{-D_f q^2 t} + (1-f) e^{-D_s q^2 t}                       both Gamma ~ q^2, f const
  fBm            exp(-q^2 K t^alpha)                                         Gamma ~ q^(2/alpha)
  confined (OU)  exp(-q^2 s^2 (1 - e^{-t D_c / s^2})) * e^{-D_L q^2 t}        fast step amplitude 1-e^{-q^2 s^2}
                                                                             grows with q; fast rate ~ q^0 at
                                                                             small q s (cage size, not q^2)
  exchange       1^T exp(M t) p_eq,  M = [[-D_f q^2 - k_on, k_off],          rates -> k_on + k_off (q^0) at low
                                      [k_on, -D_b q^2 - k_off]]              q, D q^2 + k at high q

A camera pixel of an iSCAT/COBRI movie sees all q of the iPSF at once, so here the movie is
split into spatial-frequency bands (Gaussian annuli in |q|) and each band gets its own kernel:
S_b(q) = S_iPSF(q) * P(q)^2 * H_b(q)^2, with P the preprocessing high-pass (the per-frame
division by a sigma=4 px Gaussian blur) and H_b the band filter. In each band the iPSF kernel
turns G(tau) into apparent D's; for two Brownian populations they are THE SAME in every band.

Everything is numpy (+ utils.ipsf_kernel). scipy is used only if present (gaussian blur).
"""
import math

import numpy as np

from . import ipsf_kernel as ik
from . import xpu

try:                                           # scipy only for the real-data preprocessing blur
    from scipy.ndimage import gaussian_filter as _sp_gauss
except Exception:                              # pragma: no cover
    _sp_gauss = None


# ═════════════════════════════ models ═════════════════════════════════════
def isf(q2, t, m):
    """F(q, t) -> array (len(t), len(q2)).  q2 in um^-2, t in s, D in um^2/s, rates in 1/s."""
    q2 = np.asarray(q2, float)[None, :]
    t = np.asarray(t, float)[:, None]
    k = m['kind']
    if k == 'brown':
        return np.exp(-m['D'] * q2 * t)
    if k == 'twopop':
        f = m['f']
        return f * np.exp(-m['Df'] * q2 * t) + (1 - f) * np.exp(-m['Ds'] * q2 * t)
    if k == 'fbm':
        return np.exp(-m['K'] * q2 * t ** m['alpha'])
    if k == 'twopop_k':                  # two populations, each rate = D q^2 + k (q-independent part)
        f = m['f']
        return (f * np.exp(-(m['Df'] * q2 + m['kf']) * t) + (1 - f) * np.exp(-(m['Ds'] * q2 + m['ks']) * t))
    if k == 'twopop_nu':                 # two populations, rate = D q_ref^2 (q/q_ref)^nu (shared nu)
        f = m['f']; sc_ = (q2 / Q2_REF) ** (m['nu'] / 2) * Q2_REF
        return f * np.exp(-m['Df'] * sc_ * t) + (1 - f) * np.exp(-m['Ds'] * sc_ * t)
    if k == 'confined':
        s2 = m['sigma'] ** 2
        return np.exp(-q2 * s2 * (1 - np.exp(-t * m['Dc'] / s2)) - m['DL'] * q2 * t)
    if k == 'exchange':
        a = m['Df'] * q2[0]; b = m['Db'] * q2[0]; kon, koff = m['kon'], m['koff']
        pf, pb = koff / (kon + koff), kon / (kon + koff)
        tr = -(a + b + kon + koff)
        disc = np.sqrt((a + kon - b - koff) ** 2 + 4 * kon * koff)
        lp, lm = (tr + disc) / 2, (tr - disc) / 2
        c = -(a * pf + b * pb)
        return (np.exp(lp[None] * t) * (c - lm)[None] - np.exp(lm[None] * t) * (c - lp)[None]) / (lp - lm)[None]
    raise ValueError(k)


def describe(m):
    k = m['kind']
    if k == 'brown':
        return f"Brownian D={m['D']:.3g}"
    if k == 'twopop':
        return f"two pops D_s={m['Ds']:.3g}, D_f={m['Df']:.3g} um2/s, f_fast={m['f']:.2f}"
    if k == 'fbm':
        return (f"fBm alpha={m['alpha']:.3f}, K={m['K']:.3g} um2 s^-a "
                f"(D*(1ms)={m['K'] * 1e-3 ** (m['alpha'] - 1):.3g}, D*(5ms)={m['K'] * 5e-3 ** (m['alpha'] - 1):.3g})")
    if k == 'twopop_k':
        return (f"two pops + q-independent rates: D_s={m['Ds']:.3g}, D_f={m['Df']:.3g} um2/s, f_fast={m['f']:.2f}, "
                f"k_s={m['ks']:.3g}, k_f={m['kf']:.3g} 1/s")
    if k == 'twopop_nu':
        return f"two pops, Gamma ~ q^nu: D_s(q=9)={m['Ds']:.3g}, D_f(q=9)={m['Df']:.3g}, f_fast={m['f']:.2f}, nu={m['nu']:.2f}"
    if k == 'confined':
        tau = m['sigma'] ** 2 / m['Dc']
        return (f"confined sigma={m['sigma'] * 1e3:.0f} nm, D_cage={m['Dc']:.3g}, D_escape={m['DL']:.3g} um2/s "
                f"(cage time {tau * 1e3:.3g} ms)")
    if k == 'exchange':
        return (f"exchange D_free={m['Df']:.3g}, D_bound={m['Db']:.3g} um2/s, k_on={m['kon']:.3g}, "
                f"k_off={m['koff']:.3g} 1/s (bound {m['kon'] / (m['kon'] + m['koff']):.2f}, "
                f"residence {1e3 / m['koff']:.3g} ms)")
    return str(m)


# parameterisation for fitting: unconstrained box coordinates -> model dict
SPECS = {
    'brown':    (('log10 D',), (-3.0,), (3.0,)),
    'twopop_k': (('log10 D_s', 'log10 D_f/D_s', 'f_fast', 'log10 k_s', 'log10 k_f'),
                 (-3.0, 0.3, 0.02, -2.0, -2.0), (2.0, 4.0, 0.98, 3.0, 4.0)),
    'twopop_nu': (('log10 D_s(q=9)', 'log10 D_f/D_s', 'f_fast', 'nu'), (-3.0, 0.3, 0.02, 0.0), (2.0, 4.0, 0.98, 3.0)),
    'twopop':   (('log10 D_s', 'log10 D_f/D_s', 'f_fast'), (-3.0, 0.3, 0.02), (2.0, 4.0, 0.98)),
    'fbm':      (('log10 D*(1ms)', 'alpha'), (-3.0, 0.05), (3.0, 1.3)),
    'confined': (('log10 sigma[um]', 'log10 D_cage', 'log10 D_escape'), (-2.3, -2.0, -5.0), (0.0, 3.0, 1.0)),
    # bound state immobile (D_b = 1e-4 um^2/s): the slow stage comes from unbinding (k_off), not from
    # diffusion. A MOBILE bound state with slow exchange is, on these timescales, two populations.
    'exchange': (('log10 D_free', 'log10 k_on', 'log10 k_off'), (-1.0, -1.0, -1.0), (3.0, 4.0, 4.0)),
}
FIT_MODELS = ('twopop', 'fbm', 'confined', 'exchange', 'brown')
EXT_MODELS = ('twopop_k', 'twopop_nu')
Q2_REF = 81.0                            # um^-2 (q = 9 rad/um), reference for twopop_nu


def theta_to_model(kind, th):
    th = np.asarray(th, float)
    if kind == 'brown':
        return dict(kind=kind, D=10 ** th[0])
    if kind == 'twopop':
        return dict(kind=kind, Ds=10 ** th[0], Df=10 ** (th[0] + th[1]), f=float(th[2]))
    if kind == 'twopop_k':
        return dict(kind=kind, Ds=10 ** th[0], Df=10 ** (th[0] + th[1]), f=float(th[2]), ks=10 ** th[3], kf=10 ** th[4])
    if kind == 'twopop_nu':
        return dict(kind=kind, Ds=10 ** th[0], Df=10 ** (th[0] + th[1]), f=float(th[2]), nu=float(th[3]))
    if kind == 'fbm':
        a = float(th[1])
        return dict(kind=kind, alpha=a, K=10 ** th[0] * 1e-3 ** (1 - a))
    if kind == 'confined':
        return dict(kind=kind, sigma=10 ** th[0], Dc=10 ** th[1], DL=10 ** th[2])
    if kind == 'exchange':
        return dict(kind=kind, Df=10 ** th[0], Db=1e-4, kon=10 ** th[1], koff=10 ** th[2])
    raise ValueError(kind)


# ═════════════════════════════ expected pipeline curve ═════════════════════
class Pipe:
    """The estimator the data went through: lags `taus` (frames), record length T (after trimming),
    optional centred boxcar high-pass W, frame time dt, and the band spectrum (q2 [m^-2], S)."""

    def __init__(self, taus, T, dt, q2, S, hp_W=None, n_log=480):
        self.taus = np.asarray(taus, int)
        self.T, self.dt, self.W = int(T), float(dt), (int(hp_W) if hp_W else None)
        self.q2_um = np.asarray(q2, float) * 1e-12
        self.S = np.asarray(S, float) / np.sum(S)
        self.L = self.T + (self.W or 0) + 2
        g = np.unique(np.r_[0, np.round(np.logspace(0, np.log10(self.L - 1), n_log)).astype(int)])
        self.lag_grid = g
        self.q2_eff_um = float((self.q2_um * self.S).sum())

    def acf(self, m):
        """Ideal normalised ACF of the band signal at every lag 0..L-1 (interpolated from a log grid)."""
        cg = isf(self.q2_um, self.lag_grid * self.dt, m) @ self.S
        return np.interp(np.arange(self.L), self.lag_grid, cg)

    def expected(self, m):
        c = self.acf(m)
        if self.W:
            c = ik.highpass_acf(c, self.W)[:self.T]
        return ik.finite_t_expected(c[:self.T], self.taus, self.T)

    def kernel(self, D_um):
        """Brownian iPSF kernel columns (same as ik.ipsf_kernel) for this band."""
        return np.stack([self.expected(dict(kind='brown', D=d)) for d in D_um], 1)


# ═════════════════════════════ fitting ═════════════════════════════════════
def _nelder_mead(f, x0, step, n_iter=300, tol=1e-9):
    n = len(x0)
    pts = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(n_iter):
        o = np.argsort(vals); pts = [pts[i] for i in o]; vals = [vals[i] for i in o]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + 1e-12):
            break
        c = np.mean(pts[:-1], 0)
        xr = c + (c - pts[-1]); fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1]); fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c); fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def fit_model(kind, pipes, gs, sigs, n_rand=40, n_refine=3, n_iter=250, seed=0, x0=None):
    """Joint fit of one model to curves gs[b] (sigmas sigs[b]) through pipes[b], shared physical
    parameters, a free amplitude A_b in [0, 1] per curve (white-noise share = 1 - A_b).

    Returns dict(kind, model, theta, chi2, n, k, bic, A, curves, rms_over_noise).
    """
    names, lo, hi = SPECS[kind]
    lo, hi = np.array(lo), np.array(hi)
    gs = [np.asarray(g, float) for g in gs]
    ws = [1.0 / np.asarray(s, float) ** 2 * np.ones_like(g) for s, g in zip(sigs, gs)]

    def evaluate(u):
        uc = np.clip(u, 0, 1)
        th = lo + uc * (hi - lo)
        m = theta_to_model(kind, th)
        chi, As, es = 0.0, [], []
        for p, g, w in zip(pipes, gs, ws):
            e = p.expected(m)
            if not np.all(np.isfinite(e)):
                return 1e30, None
            A = float(np.clip((w * e * g).sum() / max((w * e * e).sum(), 1e-30), 0, 1))
            chi += float((w * (A * e - g) ** 2).sum()); As.append(A); es.append(A * e)
        return chi + 1e3 * float(((u - uc) ** 2).sum()) * (1 + chi), (m, th, As, es)

    f = lambda u: evaluate(u)[0]
    rng = np.random.default_rng(seed)
    k = len(lo)
    if x0 is not None:
        starts = [(np.clip((np.asarray(x0) - lo) / (hi - lo), 0, 1))]
    else:
        # Latin-hypercube screen, then Nelder-Mead from the best few
        U = (rng.permuted(np.tile(np.arange(n_rand), (k, 1)), axis=1).T + rng.random((n_rand, k))) / n_rand
        sv = np.array([f(u) for u in U])
        starts = list(U[np.argsort(sv)[:n_refine]])
    best = None
    for u0 in starts:
        u, v = _nelder_mead(f, u0, np.full(k, 0.08 if x0 is None else 0.03), n_iter=n_iter)
        u, v = _nelder_mead(f, u, np.full(k, 0.02), n_iter=n_iter // 2)
        if best is None or v < best[1]:
            best = (u, v)
    chi, (m, th, As, es) = evaluate(best[0])
    n = int(sum(len(g) for g in gs))
    kk = k + len(gs)
    rms = [float(np.sqrt(np.mean(((e - g) * np.sqrt(w)) ** 2))) for e, g, w in zip(es, gs, ws)]
    return dict(kind=kind, model=m, theta=th.tolist(), names=names, chi2=chi, n=n, k=kk,
                bic=chi + kk * math.log(n), A=As, curves=[e.tolist() for e in es], rms_over_noise=rms,
                text=describe(m))


def _pmap(fn, args, procs):
    """map over a fork Pool (fits are CPU work; children never touch the GPU)."""
    if procs and procs > 1 and len(args) > 1:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(procs, len(args))) as pool:
            return pool.starmap(fn, args)
    return [fn(*a) for a in args]


def _fit_kw(kind, pipes, gs, sigs, seed, x0, n_iter):
    return fit_model(kind, pipes, gs, sigs, seed=seed, x0=x0, n_iter=n_iter)


def compare_models(pipes, gs, sigs, kinds=FIT_MODELS, seed=0, verbose=True, procs=1):
    """Fit every model; noise inflated by sqrt(min reduced chi2) when the best model is > 1
    (so systematics common to all models do not blow up the Delta BIC). Returns dict."""
    fl = _pmap(_fit_kw, [(k, pipes, gs, sigs, seed, None, 250) for k in kinds], procs)
    fits = dict(zip(kinds, fl))
    best = min(fits.values(), key=lambda r: r['chi2'])
    red = best['chi2'] / max(best['n'] - best['k'], 1)
    infl = max(red, 1.0)
    for r in fits.values():
        r['chi2_scaled'] = r['chi2'] / infl
        r['bic_scaled'] = r['chi2_scaled'] + r['k'] * math.log(r['n'])
    ref = fits['twopop']['bic_scaled'] if 'twopop' in fits else best['bic_scaled']
    for r in fits.values():
        r['dBIC_vs_twopop'] = r['bic_scaled'] - ref
    if verbose:
        print(f'  noise inflation (best reduced chi2) = {red:.2f}')
        for k, r in sorted(fits.items(), key=lambda kv: kv[1]['bic_scaled']):
            print(f"  {k:9s} chi2={r['chi2']:9.1f}  BIC-BIC(twopop)={r['dBIC_vs_twopop']:+8.1f}  "
                  f"rms/noise={np.mean(r['rms_over_noise']):.2f}   {r['text']}")
    return dict(fits=fits, inflation=infl, best=min(fits, key=lambda k: fits[k]['bic_scaled']))


# ═════════════════════════════ spectra, bands ══════════════════════════════
def preprocess_transfer(q2_m, sigma_px, pixel_m):
    """Linearised transfer of `frame / gaussian_filter(frame, sigma_px)`: 1 - exp(-q^2 s^2 / 2)."""
    s = sigma_px * pixel_m
    return 1.0 - np.exp(-np.asarray(q2_m) * s * s / 2.0)


def band_filter(q_um, center, width):
    """Gaussian annulus in |q| (rad/um). center None = all q (1)."""
    if center is None:
        return np.ones_like(q_um)
    return np.exp(-0.5 * ((q_um - center) / width) ** 2)


def compress_q(q2, S, n_bins=400, tail=1e-7):
    """Merge modes into n_bins bins UNIFORM IN |q| (S-weighted centres) over the support of S.
    (ik.ipsf_spectrum's bins are uniform in |q|^2 up to the camera Nyquist, far too coarse at the
    low q where a band filter varies.)"""
    q = np.sqrt(q2)
    o = np.argsort(q)
    c = np.cumsum(S[o]) / S.sum()
    qmax = q[o][min(np.searchsorted(c, 1 - tail), len(c) - 1)] * 1.0001
    m = q <= qmax
    edges = np.linspace(0, qmax, n_bins + 1)
    idx = np.clip(np.digitize(q[m], edges) - 1, 0, n_bins - 1)
    Sb = np.bincount(idx, weights=S[m], minlength=n_bins)
    Qb = np.bincount(idx, weights=S[m] * q2[m], minlength=n_bins)
    k = Sb > 0
    return Qb[k] / Sb[k], Sb[k] / Sb[k].sum()


def band_spectra(q2, S, bands, pre_sigma_px, pixel_m, n_bins=400):
    """[(name, q2, S_b)] for every band. q2 [m^-2], S: the EXACT per-mode spectrum
    (ik.ipsf_spectrum(..., n_q2_bins=None)); filters are applied per mode, then compressed."""
    q2 = np.asarray(q2, float); S = np.asarray(S, float)
    P2 = preprocess_transfer(q2, pre_sigma_px, pixel_m) ** 2 if pre_sigma_px else 1.0
    q_um = np.sqrt(q2) * 1e-6
    out = []
    for name, c, w in bands:
        Sb = S * P2 * band_filter(q_um, c, w) ** 2
        out.append((name,) + compress_q(q2, Sb, n_bins))
    return out


# ═════════════════════════════ movie processing ════════════════════════════
def gauss_blur(img, sigma):
    """Per-frame blur on the CPU (scipy if present, else periodic FFT; tests only)."""
    if _sp_gauss is not None:
        return _sp_gauss(img, sigma)
    return xpu._fft_blur(np.asarray(img), sigma)


def preprocess_(v, sigma_px=4.0, chunk_rows=32, chunk_frames=250):
    """Same as the one-shot notebook: divide by the temporal median, then each frame by its blur
    (scipy gaussian_filter, sigma px, reflect). In place on the host array v (T, H, W); the work runs
    on the GPU when xpu.on_gpu()."""
    X = xpu.xp()
    T, H, W = v.shape
    for r in range(0, H, chunk_rows):
        blk = xpu.asxp(v[:, r:r + chunk_rows])
        med = X.median(blk, axis=0)
        v[:, r:r + chunk_rows] = xpu.asnp(blk / (med[None] + 1e-10))
    for t in range(0, T, chunk_frames):
        blk = xpu.asxp(v[t:t + chunk_frames])
        v[t:t + chunk_frames] = xpu.asnp(blk / (xpu.gaussian_filter(blk, (0, sigma_px, sigma_px)) + 1e-10))
    xpu.free_mem()
    return v


def bandpass_movie(v, pixel_m, center, width, out=None, chunk=200):
    """Spatial band-pass of every frame (Gaussian annulus in |q|, rad/um). Returns float32 movie (host)."""
    X = xpu.xp()
    T, H, W = v.shape
    ky = 2 * np.pi * np.fft.fftfreq(H, d=pixel_m)[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(W, d=pixel_m)[None, :]
    Hq = xpu.asxp(band_filter(np.sqrt(kx ** 2 + ky ** 2) * 1e-6, center, width))
    out = np.empty((T, H, W), np.float32) if out is None else out
    for s in range(0, T, chunk):
        blk = xpu.asxp(v[s:s + chunk], dtype=np.float64)
        blk = blk - blk.mean(axis=(1, 2), keepdims=True)
        out[s:s + chunk] = xpu.asnp(X.fft.irfft2(X.fft.rfft2(blk) * Hq[None], s=(H, W)))
    xpu.free_mem()
    return out


def highpass_video_(v, W, chunk_rows=16):
    """ik.highpass_video_ on either backend: in-place centred boxcar high-pass along time (shrinking edges)."""
    if not xpu.on_gpu():
        return ik.highpass_video_(v, W, chunk_rows)
    X = xpu.xp()
    m = int(W) // 2
    T = v.shape[0]
    t = np.arange(T)
    lo = xpu.asxp(np.clip(t - m, 0, T)); hi = xpu.asxp(np.clip(t + m + 1, 0, T))
    cnt = (hi - lo).astype(np.float64)
    for r in range(0, v.shape[1], chunk_rows):
        blk = xpu.asxp(v[:, r:r + chunk_rows], dtype=np.float64)
        cs = X.concatenate([X.zeros((1,) + blk.shape[1:]), X.cumsum(blk, 0)], 0)
        mean = (cs[hi] - cs[lo]) / cnt[:, None, None]
        v[:, r:r + chunk_rows] = xpu.asnp((blk - mean).astype(np.float32))
    xpu.free_mem()
    return v


def make_blocks(mask, n_side=4):
    """Split the mask into ~n_side^2 equal-count spatial blocks (x quantiles, then y quantiles)."""
    ys, xs = np.nonzero(mask)
    bid = np.zeros(len(xs), int)
    xe = np.quantile(xs, np.linspace(0, 1, n_side + 1))
    xb = np.clip(np.searchsorted(xe, xs, side='right') - 1, 0, n_side - 1)
    for i in range(n_side):
        s = xb == i
        ye = np.quantile(ys[s], np.linspace(0, 1, n_side + 1))
        bid[s] = i * n_side + np.clip(np.searchsorted(ye, ys[s], side='right') - 1, 0, n_side - 1)
    return bid


def block_sums(X, taus, bid, n_blocks, chunk=4096):
    """nor1 estimator pieces per spatial block.  X (T, N) per-pixel series of the masked pixels.
    Returns num (n_blocks, ntau) = sum_px C_hat(tau), den (n_blocks,) = sum_px C_hat(0). float64, GPU if on."""
    xp = xpu.xp()
    T = X.shape[0]
    num = xp.zeros((n_blocks, len(taus))); den = xp.zeros(n_blocks)
    for s in range(0, X.shape[1], chunk):
        dx = xpu.asxp(X[:, s:s + chunk], dtype=np.float64)
        dx = dx - dx.mean(0)
        b = xpu.asxp(bid[s:s + chunk])
        den += xp.bincount(b, (dx * dx).mean(0), minlength=n_blocks)
        for k, tau in enumerate(taus):
            num[:, k] += xp.bincount(b, (dx[:T - tau] * dx[tau:]).mean(0), minlength=n_blocks)
    num, den = xpu.asnp(num), xpu.asnp(den)
    xpu.free_mem()
    return num, den


def curve_from_blocks(num, den, drop=None):
    keep = np.ones(len(den), bool)
    if drop is not None:
        keep[drop] = False
    return num[keep].sum(0) / den[keep].sum()


def jackknife_sigma(num, den):
    n = len(den)
    loo = np.array([curve_from_blocks(num, den, i) for i in range(n)])
    return np.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0)), loo


def band_curves(v, mask, pixel_m, bands, taus, hp_W, n_side=4, log=print):
    """For each band: band-pass -> temporal high-pass -> trim -> nor1 ROI curve over `mask`,
    jackknife sigma over spatial blocks, and the two halves (for the half-split noise).
    v: preprocessed movie (T, H, W) float32 (not modified)."""
    T = v.shape[0]
    bid = make_blocks(mask, n_side)
    nb = int(bid.max()) + 1
    out = {}
    buf = np.empty(v.shape, np.float32)
    for name, c, w in bands:
        bandpass_movie(v, pixel_m, c, w, out=buf)
        if hp_W:
            highpass_video_(buf, hp_W)
            m = hp_W // 2
            seg = buf[m:T - m]
        else:
            seg = buf
        X = seg[:, mask]                                     # (Th, N)
        Th = X.shape[0]; h = Th // 2
        num, den = block_sums(X, taus, bid, nb)
        n1, d1 = block_sums(X[:h], taus, bid, nb)
        n2, d2 = block_sums(X[h:], taus, bid, nb)
        del X
        g = curve_from_blocks(num, den)
        sig_jk, loo = jackknife_sigma(num, den)
        g1, g2 = curve_from_blocks(n1, d1), curve_from_blocks(n2, d2)
        half = float(np.sqrt(((g1 - g2) ** 2).mean()) / 2)
        # Two noise estimates per tau, take the larger:
        #  * jackknife over spatial blocks: blind to fluctuations every block shares (the realised power
        #    of each spatial mode is a global quantity; band filters correlate pixels over ~1/width)
        #  * temporal halves: (g1 - g2)^2 / 4, smoothed over 5 neighbouring lags (one sample per lag)
        r = (g1 - g2) ** 2 / 4
        sig_half = np.sqrt(np.convolve(np.r_[r[:2][::-1], r, r[-2:][::-1]], np.ones(5) / 5, 'valid'))
        sig = np.maximum(sig_jk, sig_half)
        out[name] = dict(g=g, sig=sig, sig_jk=sig_jk, sig_half=sig_half, g1=g1, g2=g2, half_noise=half,
                         num=num, den=den, T=Th, n_px=int(mask.sum()), var=float(den.sum() / mask.sum()))
        log(f'  band {name:>8s}: G(1)={g[0]:.3f}  G(tau_max)={g[-1]:.3f}  sigma(median) {np.median(sig):.5f} '
            f'(jackknife {np.median(sig_jk):.5f}, half-split noise {half:.5f})')
    del buf
    return out


# ═════════════════════════════ movie simulation ════════════════════════════
def ipsf_2d_spectrum(N, cam_px_m, bin_factor, wavelength, NA, n_medium, z_list, geometry='transmission'):
    """|FT iPSF|^2 * box^2 on the binned N x N grid (static height average), and its |q|^2 [m^-2].
    Uses a fine grid of N*bin_factor camera pixels so the binned-grid frequencies are a subset."""
    nf = N * bin_factor
    stack = ik.scalar_ipsf_stack(z_list, n_pix=nf, pixel_size=cam_px_m, wavelength=wavelength,
                                 NA=NA, n_medium=n_medium, geometry=geometry)
    box2 = ik.box_transfer(nf, bin_factor) ** 2
    S = np.zeros((nf, nf))
    for img in stack:
        S += np.abs(np.fft.fft2(img - img.mean())) ** 2 * box2
    S /= len(stack)
    idx = np.r_[0:N // 2, nf - N // 2:nf]                  # fine-grid indices of the binned grid's modes
    S2 = S[np.ix_(idx, idx)]
    k = 2 * np.pi * np.fft.fftfreq(N, d=cam_px_m * bin_factor)
    q2 = k[:, None] ** 2 + k[None, :] ** 2
    S2[0, 0] = 0.0
    return q2, S2


def synth_movie(model, q2_2d, S2d, T, dt, rng, white=0.12, contrast=0.01, M=1 << 14, chunk=256, frame_chunk=128):
    """Gaussian-field movie (T, N, N) float32 (host) = 1 + contrast * field + white noise.

    Every spatial Fourier mode q is an independent complex stationary Gaussian process with
    autocovariance S(q) F(q, t) (many independent scatterers; exact for any of the models), drawn by
    circulant embedding of length M (>= 2T). Runs on the GPU when xpu.on_gpu().
    rng: a numpy Generator (CPU) or an int seed (either backend; a seed gives xpu.rng(seed)).
    Returns (movie, info)."""
    X = xpu.xp()
    if isinstance(rng, (int, np.integer)):
        rng = xpu.rng(int(rng))
    N = q2_2d.shape[0]
    assert M >= 2 * T
    sel = np.flatnonzero(S2d.ravel() > S2d.max() * 1e-6)
    q2s = q2_2d.ravel()[sel] * 1e-12
    Ss = S2d.ravel()[sel]
    uq, inv = np.unique(np.round(q2s, 6), return_inverse=True)
    lags = np.arange(M // 2 + 1) * dt
    neg = 0.0
    lam = X.empty((len(uq), M))
    for s in range(0, len(uq), 64):
        F = xpu.asxp(isf(uq[s:s + 64], lags, model).T)       # (nq, M/2+1)
        r = X.concatenate([F, F[:, 1:M // 2][:, ::-1]], 1)
        e = X.fft.fft(r, axis=1).real
        neg = max(neg, float((X.clip(-e, 0, None).sum(1) / X.abs(e).sum(1)).max()))
        lam[s:s + 64] = X.clip(e, 0, None)
    inv_x = xpu.asxp(inv); Ss_x = xpu.asxp(Ss)
    modes = X.empty((T, len(sel)), np.complex64)
    for s in range(0, len(sel), chunk):
        j = xpu.asxp(np.arange(s, min(s + chunk, len(sel))))
        z = rng.standard_normal((len(j), M)) + 1j * rng.standard_normal((len(j), M))
        y = X.fft.fft(X.sqrt(lam[inv_x[j]] / M) * z, axis=1)[:, :T]
        modes[:, j] = (y * X.sqrt(Ss_x[j] / 2)[:, None]).T
    del lam
    field = np.empty((T, N, N), np.float32)
    sel_x = xpu.asxp(sel)
    s1 = s2 = 0.0
    for t in range(0, T, frame_chunk):
        n = min(frame_chunk, T - t)
        grid = X.zeros((n, N * N), np.complex128)
        grid[:, sel_x] = modes[t:t + n]
        f = X.fft.ifft2(grid.reshape(n, N, N)).real.astype(np.float32)
        s1 += float(f.astype(np.float64).sum()); s2 += float((f.astype(np.float64) ** 2).sum())
        field[t:t + n] = xpu.asnp(f)
    del modes
    nn = field.size
    sd = math.sqrt(max(s2 / nn - (s1 / nn) ** 2, 1e-300))
    wsd = contrast * math.sqrt(white / (1 - white)) if white else 0.0
    for s in range(0, T, 250):                              # chunked: no full-size float64 temporary
        blk = xpu.asxp(field[s:s + 250]) * np.float32(contrast / sd)
        if wsd:
            blk += (rng.standard_normal(blk.shape) * wsd).astype(np.float32)
        field[s:s + 250] = xpu.asnp(blk + np.float32(1.0))
    xpu.free_mem()
    return field, dict(neg_eig_frac=neg, n_modes=len(sel))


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


# ═════════════════════════════ per-band CONTIN + q scaling ═════════════════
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


def wls_slope(x, y, se):
    """Weighted least-squares slope of y vs x with SE (inflated by sqrt(chi2_red) if > 1)."""
    x, y, se = (np.asarray(a, float) for a in (x, y, se))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(se) & (se > 0)
    x, y, se = x[ok], y[ok], se[ok]
    if len(x) < 2:
        return np.nan, np.nan
    w = 1 / se ** 2
    xm = (w * x).sum() / w.sum(); ym = (w * y).sum() / w.sum()
    sxx = (w * (x - xm) ** 2).sum()
    b = (w * (x - xm) * (y - ym)).sum() / sxx
    s = math.sqrt(1 / sxx)
    if len(x) > 2:
        chi = (w * (y - ym - b * (x - xm)) ** 2).sum() / (len(x) - 2)
        s *= math.sqrt(max(chi, 1.0))
    return float(b), float(s)


def fisher_se_twopop(pipe, g, sig, theta, A):
    """SE of (log10 D_s, log10 D_f, f) from the curvature of chi2 (free amplitude included),
    inflated by sqrt(reduced chi2) if > 1."""
    th = np.r_[np.asarray(theta, float), A]

    def mdl(x):
        return x[3] * pipe.expected(theta_to_model('twopop', x[:3]))
    f0 = mdl(th)
    J = np.empty((len(g), 4))
    for i, h in enumerate((1e-3, 1e-3, 1e-3, 1e-3)):
        d = np.zeros(4); d[i] = h
        J[:, i] = (mdl(th + d) - mdl(th - d)) / (2 * h)
    w = 1 / np.asarray(sig) ** 2
    try:
        C = np.linalg.inv((J * w[:, None]).T @ J)
    except np.linalg.LinAlgError:
        return np.full(3, np.nan)
    red = float((w * (f0 - g) ** 2).sum() / max(len(g) - 4, 1))
    C *= max(red, 1.0)
    T = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0]], float)    # -> log Ds, log Df, f
    return np.sqrt(np.clip(np.diag(T @ C @ T.T), 0, None))


def per_band_twopop(pipes, curves, names, log=print, procs=1):
    """Free two-population fit in each band (+ jackknife over spatial blocks and curvature for the SEs)."""
    fits = _pmap(_fit_kw, [('twopop', [p], [curves[nm]['g']], [curves[nm]['sig']], 0, None, 250)
                           for p, nm in zip(pipes, names)], procs)
    jobs, owner = [], []
    for b, (p, nm) in enumerate(zip(pipes, names)):
        cv = curves[nm]
        for i in range(len(cv['den'])):
            jobs.append(('twopop', [p], [curve_from_blocks(cv['num'], cv['den'], i)], [cv['sig']], 0,
                         fits[b]['theta'], 120))
            owner.append(b)
    jfits = _pmap(_fit_kw, jobs, procs)
    rows = []
    for b, (p, nm) in enumerate(zip(pipes, names)):
        cv, fit = curves[nm], fits[b]
        m = fit['model']
        jk = np.array([[math.log10(f['model']['Ds']), math.log10(f['model']['Df']), f['model']['f']]
                       for f, o in zip(jfits, owner) if o == b])
        nb = len(jk)
        se_jk = np.sqrt((nb - 1) / nb * ((jk - jk.mean(0)) ** 2).sum(0))
        se_fi = fisher_se_twopop(p, cv['g'], cv['sig'], fit['theta'], fit['A'][0])
        se = np.fmax(se_jk, np.nan_to_num(se_fi, nan=0.0))      # the more conservative of the two
        row = dict(band=nm, q_eff=math.sqrt(p.q2_eff_um), Ds=m['Ds'], Df=m['Df'], f=m['f'], A=fit['A'][0],
                   se_log10Ds=float(se[0]), se_log10Df=float(se[1]), se_f=float(se[2]),
                   rms_over_noise=fit['rms_over_noise'][0])
        rows.append(row)
        log(f"  band {nm:>8s} q_eff={row['q_eff']:5.2f}/um: D_s={m['Ds']:.3g} (±{se[0]:.2f} dec)  "
            f"D_f={m['Df']:.3g} (±{se[1]:.2f} dec)  f_fast={m['f']:.2f}±{se[2]:.2f}  "
            f"rms/noise={row['rms_over_noise']:.2f}")
    return rows


def q_scaling(rows):
    """Exponent nu in Gamma ~ q^nu for the slow and fast populations, and the trend of f_fast."""
    x = np.log10([r['q_eff'] ** 2 for r in rows])
    bs, ss = wls_slope(x, np.log10([r['Ds'] for r in rows]), [r['se_log10Ds'] for r in rows])
    bf, sf = wls_slope(x, np.log10([r['Df'] for r in rows]), [r['se_log10Df'] for r in rows])
    bfr, sfr = wls_slope(x, [r['f'] for r in rows], [r['se_f'] for r in rows])
    return dict(nu_slow=2 * (1 + bs), se_nu_slow=2 * ss, nu_fast=2 * (1 + bf), se_nu_fast=2 * sf,
                f_slope_per_dec_q2=bfr, se_f_slope=sfr)


# ═════════════════════════════ criteria ════════════════════════════════════
CRIT = dict(nu_tol=0.3, nu_floor=0.3, f_tol=0.1, f_floor=0.15, dbic=10.0)


def _verdict_dev(dev, se, tol, floor):
    if not np.isfinite(dev) or not np.isfinite(se):
        return 'INCONCLUSIVE'
    if abs(dev) > 2 * se and abs(dev) > floor:
        return 'FAIL'
    if se <= tol:
        return 'PASS'
    return 'INCONCLUSIVE'


def judge_q(qs, cmp_, crit=CRIT):
    """Q1-Q4 verdicts for 'two independent Brownian populations'."""
    v = {}
    v['Q1 slow rate ~ q^2'] = _verdict_dev(qs['nu_slow'] - 2, qs['se_nu_slow'], crit['nu_tol'], crit['nu_floor'])
    v['Q2 fast rate ~ q^2'] = _verdict_dev(qs['nu_fast'] - 2, qs['se_nu_fast'], crit['nu_tol'], crit['nu_floor'])
    v['Q3 f_fast independent of q'] = _verdict_dev(qs['f_slope_per_dec_q2'], qs['se_f_slope'], crit['f_tol'],
                                                   crit['f_floor'])
    d = {k: r['dBIC_vs_twopop'] for k, r in cmp_['fits'].items() if k != 'twopop'}
    if any(x < -crit['dbic'] for x in d.values()):
        v['Q4 joint multi-band fit'] = 'FAIL'
    elif all(x > crit['dbic'] for x in d.values()):
        v['Q4 joint multi-band fit'] = 'PASS'
    else:
        v['Q4 joint multi-band fit'] = 'INCONCLUSIVE'
    vals = list(v.values())
    v['OVERALL two populations'] = ('FAIL' if 'FAIL' in vals else 'PASS' if all(x == 'PASS' for x in vals)
                                    else 'INCONCLUSIVE')
    return v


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


# ═════════════════════════════ drivers ═════════════════════════════════════
def q_test(curves, pipes, names, log=print, models=FIT_MODELS, procs=1):
    """The whole q-dependence test on band curves (names[i] <-> pipes[i]; no 'all' band here)."""
    log('per-band free two-population fits (SE = max of block jackknife and curvature):')
    rows = per_band_twopop(pipes, curves, names, log=log, procs=procs)
    qs = q_scaling(rows)
    log(f"Gamma ~ q^nu :  slow nu = {qs['nu_slow']:.2f} ± {qs['se_nu_slow']:.2f}   "
        f"fast nu = {qs['nu_fast']:.2f} ± {qs['se_nu_fast']:.2f}   (two populations: 2, 2)")
    log(f"f_fast trend : {qs['f_slope_per_dec_q2']:+.3f} ± {qs['se_f_slope']:.3f} per decade of q^2 (two populations: 0)")
    log('joint multi-band fits (shared physical parameters, free amplitude per band):')
    cmp_ = compare_models(pipes, [curves[n]['g'] for n in names], [curves[n]['sig'] for n in names],
                          kinds=models, verbose=True, procs=procs)
    v = judge_q(qs, cmp_)
    for k, x in v.items():
        log(f'  {k:32s} {x}')
    return dict(rows=rows, qs=qs, cmp=cmp_, verdict=v)


def sim_band_case(model, N, T, dt, bands, taus, hp_W, q2_exact, S_exact, optics, seed=0, white=0.12,
                  pre_sigma_px=4.0, erode_px=6, n_side=4, log=print):
    """Synthetic movie of `model` -> exactly the real-data band pipeline -> band curves.
    optics: dict(cam_px_m, bin_factor, wavelength, NA, n_medium, z_list, geometry)."""
    q2d, S2d = ipsf_2d_spectrum(N, optics['cam_px_m'], optics['bin_factor'], optics['wavelength'],
                                optics['NA'], optics['n_medium'], optics['z_list'], optics.get('geometry', 'transmission'))
    v, info = synth_movie(model, q2d, S2d, T, dt, seed if xpu.on_gpu() else np.random.default_rng(seed), white=white)
    preprocess_(v, pre_sigma_px)
    mask = np.zeros((N, N), bool); mask[erode_px:N - erode_px, erode_px:N - erode_px] = True
    px = optics['cam_px_m'] * optics['bin_factor']
    curves = band_curves(v, mask, px, bands, taus, hp_W, n_side=n_side, log=log)
    del v
    return curves, info
