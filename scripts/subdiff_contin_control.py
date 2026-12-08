"""Control test: does ONE subdiffusive population come out of our iPSF-kernel CONTIN as TWO peaks?

Motivation (2026-12-08). On the Zenodo COBRI movie the iPSF-kernel CONTIN (D6 / D9) gives two
peaks, fast ~5 and slow ~0.26 um^2/s (~20x), fast share ~0.4. The iSCORS paper (SI Supp. Fig. 5)
instead reads the drop of D* with lag time as single anomalous subdiffusion. A broad, single
subdiffusive relaxation is a positive mixture of exponentials, and CONTIN is known to split broad
spectra into separate peaks, so the bimodal P(D) is only evidence for two populations if a single
subdiffusive process run through the SAME pipeline does NOT produce it.

What is simulated (per condition, many seeds):
    per-pixel intensity = Gaussian process with autocovariance
        C(tau) = (1 - w) sum_q S(q) F(q, tau) + w delta_tau        (S(q): the same scalar iPSF
                                                                   spectrum as D6, q_eff = 9.02/um)
    subdiffusion (Gaussian displacements, e.g. fBm):  F = exp(-q^2 K t^alpha),  MSD = 4 K t^alpha,
        apparent D*(t) = MSD / 4t = K t^(alpha - 1)
    two populations (positive control):  F = f exp(-q^2 D_f t) + (1 - f) exp(-q^2 D_s t)
  T = 5000 frames at 5000 fps, the exact pipeline estimator ('nor1': sample-mean subtraction,
  C_hat(tau)/C_hat(0)), ROI curve = sum C_hat(tau) / sum C_hat(0) (= ik.roi_curve), halves for the
  noise estimate, and the D9 drift high-pass (centred boxcar W = 1501, trimmed -> T_eff = 3500).
  The number of independent pixels is set so that the half-split noise matches the real ROI
  (~0.0023 for the whole nucleus, D3).
Then the same CONTIN as D6/D9: iPSF kernel with the finite-T expected estimator (+ the high-pass
for D9), white-noise nugget, tau=0 anchor, lambda in {1e-4, 1e-3, 1e-2}, same peak finder,
same verdict rules.

Model comparison on every simulated curve (and, via patch_d12, on the real curve):
  (a) two Brownian populations in the iPSF kernel (D_f, D_s, a_f, a_s; nugget = rest)
  (b) single subdiffusion in the iPSF kernel (alpha, K, A)
both with the same finite-T + high-pass expected estimator.

Numpy only (no scipy): run with any python that has numpy.
    python scripts/subdiff_contin_control.py --out docs/subdiff_control_2026-12-08
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import utils.ipsf_kernel as ik  # noqa: E402

# ── acquisition / optics: identical to iscors_one_shot_diagnostics.ipynb ──
FRAME_RATE_HZ = 5000.0
DT = 1.0 / FRAME_RATE_HZ
RECON_TAUS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128)
T_REC = 5000
HP_W = 1501
CAM_PIXEL_NM, OBJ_NA, WAVELENGTH_NM, N_MEDIUM = 42.0, 1.49, 660.0, 1.38
IPSF_Z_NM = (-300, -150, 0, 150, 300)
BIN_FACTOR = 2
LAMBDAS = (1e-4, 1e-3, 1e-2)
SPLIT_D = 1.0              # um^2/s: slow | fast boundary used for the fast share (D9 used ~1.1)
WHITE = 0.12               # white-noise share of the variance (real data: 0.10-0.16)
TARGET_NOISE = 0.00227     # half-split noise of the real whole-nucleus ROI curve (D3)
M_EMB = 1 << 14            # circulant-embedding length (>= 2 T)


# ───────────────────────── optics ─────────────────────────
def ipsf_q2S():
    px = CAM_PIXEL_NM * 1e-9
    stack = ik.scalar_ipsf_stack([z * 1e-9 for z in IPSF_Z_NM], n_pix=256, pixel_size=px,
                                 wavelength=WAVELENGTH_NM * 1e-9, NA=OBJ_NA,
                                 n_medium=N_MEDIUM, geometry='transmission')
    return ik.ipsf_spectrum(stack, px, bin_factor=BIN_FACTOR, n_q2_bins=512)


Q2, S = ipsf_q2S()
Q2E = ik.effective_q2(Q2, S)
D_GRID = ik.d_grid(RECON_TAUS, DT, Q2E, n=80, pad=10.0)      # m^2/s, same as _d6_kernel
D_UM = D_GRID * 1e12


def acf_F(lags, model):
    """sum_q S(q) F(q, t) at integer lags (no white noise), C(0) = 1."""
    t = np.asarray(lags, float) * DT
    q2 = Q2 * 1e-12                                          # um^-2
    if model['kind'] == 'subdiff':
        x = np.outer(t ** model['alpha'], q2) * model['K']   # K in um^2 s^-alpha
        return np.exp(-x) @ S
    if model['kind'] == 'twopop':
        f = model['f']
        return (f * (np.exp(-np.outer(t * model['Df'], q2)) @ S)
                + (1 - f) * (np.exp(-np.outer(t * model['Ds'], q2)) @ S))
    if model['kind'] == 'brown':
        return np.exp(-np.outer(t * model['D'], q2)) @ S
    raise ValueError(model['kind'])


def acf_full(model, L):
    c = (1 - WHITE) * acf_F(np.arange(L), model)
    c[0] += WHITE
    return c


# ───────────────────────── traces + pipeline estimator ─────────────────────────
def gp_traces(c, n, T, rng):
    """n stationary Gaussian traces of length T with autocovariance c (circulant embedding)."""
    M = M_EMB
    r = np.r_[c[:M // 2 + 1], c[1:M // 2][::-1]]
    lam = np.clip(np.fft.fft(r).real, 0, None)
    out = np.empty((n, T))
    k = 0
    while k < n:
        z = rng.standard_normal((min(64, (n - k + 1) // 2 + 1), M)) + 1j * rng.standard_normal((min(64, (n - k + 1) // 2 + 1), M))
        y = np.fft.fft(np.sqrt(lam / M) * z, axis=1)
        for part in (y.real, y.imag):
            m = min(len(part), n - k)
            if m <= 0:
                break
            out[k:k + m] = part[:m, :T]
            k += m
    return out


def highpass_rows(x, W):
    """Same filter as ik.highpass_video_ (centred boxcar, shrinking at the edges), along axis 1."""
    m = W // 2
    T = x.shape[1]
    t = np.arange(T)
    lo = np.clip(t - m, 0, T); hi = np.clip(t + m + 1, 0, T)
    cs = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, 1)], 1)
    return x - (cs[:, hi] - cs[:, lo]) / (hi - lo)


def roi_g(x):
    """ROI 'nor1' curve: sum_px C_hat(tau) / sum_px C_hat(0) (== ik.roi_curve with c0 weights)."""
    dx = x - x.mean(1, keepdims=True)
    T = dx.shape[1]
    c0 = (dx * dx).mean(1).sum()
    return np.array([(dx[:, :T - k] * dx[:, k:]).mean(1).sum() for k in RECON_TAUS]) / c0


def pipeline_curves(x):
    """raw (D6) and high-passed (D9) ROI curves + halves for one block of traces."""
    T = x.shape[1]; h = T // 2
    raw = (roi_g(x), roi_g(x[:, :h]), roi_g(x[:, h:]))
    xh = highpass_rows(x, HP_W)[:, HP_W // 2:T - HP_W // 2]
    Th = xh.shape[1]; hh = Th // 2
    hp = (roi_g(xh), roi_g(xh[:, :hh]), roi_g(xh[:, hh:]))
    return raw, hp, Th


# ───────────────────────── kernels ─────────────────────────
_KCACHE = {}


def kernels():
    if not _KCACHE:
        Th = T_REC - 2 * (HP_W // 2)
        _KCACHE['raw'] = (ik.ipsf_kernel(RECON_TAUS, DT, Q2, S, D=D_GRID, T=T_REC)[0],
                          ik.ipsf_kernel(RECON_TAUS, DT, Q2, S, D=D_GRID, T=T_REC // 2)[0])
        _KCACHE['hp'] = (ik.ipsf_kernel(RECON_TAUS, DT, Q2, S, D=D_GRID, T=Th, highpass_W=HP_W)[0],
                         ik.ipsf_kernel(RECON_TAUS, DT, Q2, S, D=D_GRID, T=Th // 2, highpass_W=HP_W)[0])
    return _KCACHE


def expected_curve(c_ideal_F, pipe):
    """Expected pipeline curve for a unit-variance ACF shape (no white) -- linear in the ACF."""
    if pipe == 'raw':
        return ik.finite_t_expected(c_ideal_F[:T_REC], RECON_TAUS, T_REC)
    Th = T_REC - 2 * (HP_W // 2)
    return ik.finite_t_expected(ik.highpass_acf(c_ideal_F[:Th + HP_W + 2], HP_W)[:Th], RECON_TAUS, Th)


# ───────────────────────── CONTIN, exactly as _pd_groups ─────────────────────────
def contin(g, g1, g2, Kf, Kh):
    noise = float(np.sqrt(((g1 - g2) ** 2).mean()) / 2.0)
    runs = []
    for lam in LAMBDAS:
        p, nug = ik.invert_kernel(g, Kf, lam=lam, return_nugget=True)
        p1 = ik.invert_kernel(g1, Kh, lam=lam); p2 = ik.invert_kernel(g2, Kh, lam=lam)
        sm, s1, s2 = (ik.spectrum_summary(x, D_UM) for x in (p, p1, p2))
        resid = float(np.sqrt(((Kf @ p - g) ** 2).mean()))
        tot = p.sum()
        runs.append(dict(lam=lam, p=p, nug=nug, s=sm, resid=resid,
                         fast_share=float(p[D_UM >= SPLIT_D].sum() / max(tot, 1e-30)),
                         halves_same=len(s1['peak_D']) == len(s2['peak_D']) == len(sm['peak_D'])))
    n_pk = [len(r['s']['peak_D']) for r in runs]
    stable = (len(set(n_pk)) == 1 and all(
        np.allclose(np.log10(r['s']['peak_D']), np.log10(runs[0]['s']['peak_D']), atol=0.15)
        for r in runs)) if n_pk[0] else False
    best = min(runs, key=lambda r: r['resid'])
    fits = best['resid'] <= 2 * noise
    if not fits:
        verdict = 'systematics'
    elif n_pk[0] > 1 and stable and best['halves_same']:
        verdict = f'{n_pk[0]} populations'
    elif n_pk[0] >= 1:
        verdict = 'ONE broad' if not stable else f'{n_pk[0]} peak(s) stable'
    else:
        verdict = 'no interior'
    return dict(noise=noise, runs=runs, verdict=verdict, n_peaks=n_pk, stable=stable,
                best_lam=best['lam'], resid_best=best['resid'])


def main_peaks(run):
    """Two largest-mass interior peaks (slow, fast) of one run, or (peak, nan)."""
    pk, ms = np.asarray(run['s']['peak_D']), np.asarray(run['s']['peak_mass'])
    if len(pk) == 0:
        return np.nan, np.nan, np.nan, np.nan
    o = np.argsort(ms)[::-1][:2]
    sel = sorted(zip(pk[o], ms[o]))
    if len(sel) == 1:
        return sel[0][0], np.nan, sel[0][1], np.nan
    return sel[0][0], sel[1][0], sel[0][1], sel[1][1]


# ───────────────────────── parametric model comparison ─────────────────────────
_SUBGRID = {}


def subdiff_table(pipe):
    """Expected pipeline curves for single subdiffusion on an (alpha, K) grid (unit amplitude)."""
    if pipe in _SUBGRID:
        return _SUBGRID[pipe]
    alphas = np.round(np.arange(0.10, 1.0001, 0.025), 3)
    L = T_REC + HP_W + 4
    tab, Ks = [], []
    for a in alphas:
        # K range so that the decay at q_eff spans ~0.1 .. 3000 frames
        tq = np.logspace(np.log10(0.05), np.log10(5000), 70) * DT
        K = 1.0 / ((Q2E * 1e-12) * tq ** a)
        rows = []
        for k_ in K:
            c = acf_F(np.arange(L), dict(kind='subdiff', alpha=a, K=k_))
            rows.append(expected_curve(c, pipe))
        tab.append(rows); Ks.append(K)
    _SUBGRID[pipe] = (alphas, np.array(Ks), np.array(tab))      # tab: (nA, nK, ntau)
    return _SUBGRID[pipe]


def fit_subdiff(g, pipe, sig):
    alphas, Ks, tab = subdiff_table(pipe)
    w = 1.0 / sig ** 2
    num = (tab * g * w).sum(-1); den = (tab * tab * w).sum(-1)
    A = np.clip(num / den, 0, 1)
    chi2 = (((tab * A[..., None] - g) ** 2) * w).sum(-1)
    i, j = np.unravel_index(np.argmin(chi2), chi2.shape)
    return dict(chi2=float(chi2[i, j]), alpha=float(alphas[i]), K=float(Ks[i, j]),
                A=float(A[i, j]), Dstar_1ms=float(Ks[i, j] * 1e-3 ** (alphas[i] - 1)),
                Dstar_5ms=float(Ks[i, j] * 5e-3 ** (alphas[i] - 1)),
                rms=float(np.sqrt(((tab[i, j] * A[i, j] - g) ** 2).mean())))


def fit_twopop(g, Kmat, sig):
    w = 1.0 / sig ** 2
    best = None
    M = Kmat.shape[1]
    for i in range(M):
        for j in range(i + 1, M):
            X = Kmat[:, [i, j]]
            XtW = X.T * w
            try:
                a = np.linalg.solve(XtW @ X, XtW @ g)
            except np.linalg.LinAlgError:
                continue
            if (a < 0).any() or a.sum() > 1:
                continue
            chi2 = float((((X @ a) - g) ** 2 * w).sum())
            if best is None or chi2 < best['chi2']:
                best = dict(chi2=chi2, Ds=float(D_UM[i]), Df=float(D_UM[j]),
                            a_s=float(a[0]), a_f=float(a[1]),
                            rms=float(np.sqrt(((X @ a - g) ** 2).mean())))
    return best


# ───────────────────────── one simulation run ─────────────────────────
def run_one(args):
    name, model, seed, npix = args
    rng = np.random.default_rng(seed)
    het = model.get('het_dec', 0.0)
    if het:
        # per-pixel lognormal spread of K (8 quantile groups)
        zq = np.array([-1.53, -0.89, -0.49, -0.16, 0.16, 0.49, 0.89, 1.53])
        xs = []
        for z in zq:
            m = dict(model); m['K'] = model['K'] * 10 ** (het * z)
            xs.append(gp_traces(acf_full(m, M_EMB // 2 + 1), npix // len(zq), T_REC, rng))
        x = np.concatenate(xs)
    else:
        x = gp_traces(acf_full(model, M_EMB // 2 + 1), npix, T_REC, rng)
    raw, hp, Th = pipeline_curves(x)
    K = kernels()
    out = dict(name=name, seed=seed)
    for pipe, cur in (('raw', raw), ('hp', hp)):
        c = contin(*cur, *K[pipe])
        best = min(c['runs'], key=lambda r: r['resid'])
        out[pipe] = dict(
            g=cur[0].tolist(), g1=cur[1].tolist(), g2=cur[2].tolist(),
            noise=c['noise'], verdict=c['verdict'], n_peaks=c['n_peaks'], stable=c['stable'],
            resid_best=c['resid_best'], best_lam=c['best_lam'],
            runs=[dict(lam=r['lam'], white=r['nug'], peaks=r['s']['peak_D'].tolist(),
                       peak_mass=r['s']['peak_mass'], slow_edge=r['s']['slow_edge_frac'],
                       fast_edge=r['s']['fast_edge_frac'], fast_share=r['fast_share'],
                       resid=r['resid'], main=list(main_peaks(r)), p=r['p'].tolist())
                  for r in c['runs']],
            best_main=list(main_peaks(best)), best_fast_share=best['fast_share'])
    return out


def calibrate_npix(model, rng_seed=123):
    n0 = 600
    rng = np.random.default_rng(rng_seed)
    nz = []
    for _ in range(4):
        x = gp_traces(acf_full(model, M_EMB // 2 + 1), n0, T_REC, rng)
        r = roi_g(x[:, :T_REC // 2]) - roi_g(x[:, T_REC // 2:])
        nz.append(np.sqrt((r ** 2).mean()) / 2)
    noise0 = float(np.mean(nz))
    return int(round(n0 * (noise0 / TARGET_NOISE) ** 2)), noise0


def conditions():
    paper_alpha = 1 + np.log(0.24 / 1.1) / np.log(5.0)          # SI Fig. 5: 1.1 @1 ms -> 0.24 @5 ms
    conds = {
        'twopop (control)': dict(kind='twopop', Df=5.0, Ds=0.26, f=0.4),
        'brownian D=1 (control)': dict(kind='brown', D=1.0),
    }
    for a in (0.3, 0.5, 0.7):
        conds[f'subdiff a={a} (D*1ms=1.1)'] = dict(kind='subdiff', alpha=a, K=1.1 * 1e-3 ** (1 - a))
    conds[f'subdiff a={paper_alpha:.2f} (SI 2-point)'] = dict(kind='subdiff', alpha=float(paper_alpha),
                                                             K=1.1 * 1e-3 ** (1 - paper_alpha))
    return conds


def matched_subdiff(pipe='hp'):
    """Single subdiffusion that best reproduces the expected curve of the two-population control
    (= the real-data-like curve): the strongest single-population alternative."""
    tw = dict(kind='twopop', Df=5.0, Ds=0.26, f=0.4)
    L = T_REC + HP_W + 4
    g = (1 - WHITE) * expected_curve(acf_F(np.arange(L), tw), pipe)
    fit = fit_subdiff(g, pipe, np.ones(len(g)))
    return dict(kind='subdiff', alpha=fit['alpha'], K=fit['K']), fit, g


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/subdiff_control_2026-12-08')
    ap.add_argument('--seeds', type=int, default=16)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--scan_seeds', type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print(f'q_eff = {np.sqrt(Q2E) * 1e-6:.2f} rad/um; D grid {D_UM[0]:.3g}..{D_UM[-1]:.3g} um^2/s')
    conds = conditions()
    m_sub, fit_m, g_tw = matched_subdiff('hp')
    print(f'matched single subdiffusion (fit to the two-pop expected HP curve): alpha={fit_m["alpha"]:.3f} '
          f'K={fit_m["K"]:.4g} A={fit_m["A"]:.3f}  D*(1ms)={fit_m["Dstar_1ms"]:.3g} D*(5ms)={fit_m["Dstar_5ms"]:.3g}'
          f'  rms vs two-pop curve {fit_m["rms"]:.5f}   ({time.time() - t0:.0f}s)')
    conds[f'subdiff a={fit_m["alpha"]:.2f} (matched to data)'] = m_sub
    conds[f'subdiff a={fit_m["alpha"]:.2f} matched + 0.3 dec het.'] = dict(m_sub, het_dec=0.3)
    # (alpha, D*(1 ms)) scan: is there ANY single subdiffusion that CONTIN turns into our two peaks?
    scan = {}
    for al in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        for ds in (0.3, 0.6, 1.1, 2.0, 4.0):
            scan[f'scan a={al} D*1ms={ds}'] = dict(kind='subdiff', alpha=al, K=ds * 1e-3 ** (1 - al))
    # noise: each hypothesis gets the number of independent pixels that gives the REAL half-split
    # noise (the noise level depends on the dynamics, the measured one is what we must match)
    npix = {}
    for n, m in list(conds.items()) + list(scan.items()):
        npix[n], _ = calibrate_npix(m)
        npix[n] = int(np.clip(npix[n], 100, 20000))
    print('independent pixels per condition:', {k: v for k, v in npix.items() if not k.startswith('scan')})
    kernels()
    jobs = [(n, m, 1000 * i + s, npix[n]) for i, (n, m) in enumerate(conds.items()) for s in range(a.seeds)]
    jobs += [(n, m, 500000 + 1000 * i + s, npix[n]) for i, (n, m) in enumerate(scan.items())
             for s in range(a.scan_seeds)]
    conds.update(scan)
    with Pool(a.procs) as pool:
        res = pool.map(run_one, jobs)
    print(f'simulations done ({time.time() - t0:.0f}s)')
    alphas, Ks, tab = subdiff_table('hp')
    np.savez(os.path.join(a.out, 'subdiff_table_hp.npz'), alphas=alphas, Ks=Ks, tab=tab)
    meta = dict(q_eff=float(np.sqrt(Q2E) * 1e-6), D_um=D_UM.tolist(), taus=list(RECON_TAUS), white=WHITE,
                npix=npix, target_noise=TARGET_NOISE, conds={k: v for k, v in conds.items()},
                matched_fit=fit_m, g_twopop_expected_hp=g_tw.tolist(), split=SPLIT_D)
    json.dump(dict(meta=meta, results=res), open(os.path.join(a.out, 'sim_results.json'), 'w'))
    print('saved', os.path.join(a.out, 'sim_results.json'))
