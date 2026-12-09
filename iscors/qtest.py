"""q-dependence test: free two-population fit per q band (SE = max of block jackknife and curvature),
rate exponent nu (Gamma ~ q^nu) per population, trend of f_fast with q, joint multi-band model
comparison, and the pre-registered verdicts Q1-Q4 (`CRIT`). `sim_band_case` runs a synthetic movie of
any model through exactly the real-data band pipeline (calibration B0)."""
import math

import numpy as np

from . import xpu
from .models import FIT_MODELS, _fit_kw, _pmap, compare_models, theta_to_model
from .movie import band_curves, curve_from_blocks, ipsf_2d_spectrum, preprocess_, synth_movie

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

