"""Decay models F(q, t), the expected pipeline curve (`Pipe`) and the joint multi-curve fits.

  model          intermediate scattering function F(q, t)                    rate scaling
  -------------  ----------------------------------------------------------  ------------------------------
  twopop         f e^{-D_f q^2 t} + (1-f) e^{-D_s q^2 t}                       both Gamma ~ q^2, f const
  fbm            exp(-q^2 K t^alpha)                                         Gamma ~ q^(2/alpha)
  confined (OU)  exp(-q^2 s^2 (1 - e^{-t D_c / s^2})) * e^{-D_L q^2 t}        fast amplitude 1-e^{-q^2 s^2}
  exchange       1^T exp(M t) p_eq,  M = [[-D_f q^2 - k_on, k_off],          slow rate -> k_off (q^0)
                                      [k_on, -D_b q^2 - k_off]]   (bound state immobile)
  brown          exp(-D q^2 t)
  twopop_k       two pops, each rate D q^2 + k   (extended fit, q-independent part)
  twopop_nu      two pops, rate ~ q^nu, shared nu (extended fit)

`Pipe` turns a model into the expected 'nor1' ROI curve of one spectrum (a q band or all q): ideal
ACF -> drift high-pass -> finite-T estimator, exactly the kernel of `ipsf_kernel`.
`fit_model` / `compare_models`: shared physical parameters across curves, a free amplitude per curve
(white share = 1 - A), Delta BIC after inflating the noise by sqrt(best reduced chi2).
"""
import math

import numpy as np

from . import ipsf_kernel as ik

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

