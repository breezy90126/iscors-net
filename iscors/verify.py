"""Reproduce the deterministic parts of the T4 run (2026-12-09) from its saved band curves, on the CPU,
without the movie, and compare with the numbers that run reported.

    python -m iscors verify-t4 [--ref reference/T4_2026-12-09] [--out verify_out]

What is recomputed: the four-band q test (per-band two-population fits with jackknife SEs, nu_slow,
nu_fast, f trend, joint five-model fits, Q1-Q4 verdicts), the extended joint fits, the Wiener filters
of the movie step (white share, purities), and the DDM Gamma(q) analysis from the T4 per-ring fits.
The model fits are seeded (seed 0), so these must agree to rounding. The parts that need the movie or
random simulations (A, B0, C, the band curves themselves, the DDM ring curves) are not covered here:
run the full pipeline for those (random parts then agree statistically, not draw by draw).
"""
import json
import os

import numpy as np

from . import ddm as ddm_
from . import models as md
from . import wiener as wn
from .pipeline import Config, Run, load_band_curves

REF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'reference', 'T4_2026-12-09')


def _cmp(rows, name, new, old, rtol):
    ok = (new == old) if isinstance(old, str) else bool(np.isclose(new, old, rtol=rtol, atol=1e-9))
    rows.append((name, new, old, ok))
    return ok


def verify_t4(ref=REF, out='verify_t4_out', rtol=1e-4, log=print):
    R0 = json.load(open(os.path.join(ref, 'results.json')))
    ext0 = json.load(open(os.path.join(ref, 'ext_fits.json')))
    r = Run(Config(out_dir=out, use_gpu=False, plots=False))
    r.setup()
    r.qtest_real(curves_npz=os.path.join(ref, 'band_curves.npz'))
    rows = []
    B, B0 = r.R['B_real'], R0['B_real']
    for a, b in zip(B['rows'], B0['rows']):
        for k in ('q_eff', 'Ds', 'Df', 'f', 'se_log10Ds', 'se_log10Df', 'se_f', 'rms_over_noise'):
            _cmp(rows, f"band {a['band']} {k}", a[k], b[k], rtol)
    for k in B0['qs']:
        _cmp(rows, f'q scaling {k}', B['qs'][k], B0['qs'][k], rtol)
    for k in B0['verdict']:
        _cmp(rows, f'verdict {k}', B['verdict'][k], B0['verdict'][k], rtol)
    for k in B0['fits']:
        _cmp(rows, f'joint fit {k} dBIC', B['fits'][k]['dBIC'], B0['fits'][k]['dBIC'], max(rtol, 1e-3))
        _cmp(rows, f'joint fit {k} chi2', B['fits'][k]['chi2'], B0['fits'][k]['chi2'], rtol)
    _cmp(rows, 'noise inflation (B)', B['inflation'], B0['inflation'], rtol)
    for k in ext0:
        _cmp(rows, f'extended fit {k} dBIC', r.R['B_ext'][k]['dBIC'], ext0[k]['dBIC'], max(rtol, 1e-3))
    # Wiener filters of the movie step (need only the fits)
    tw = r.B['cmp']['fits']['twopop']['model']
    fit_all = md.fit_model('twopop', [r.pipes['all']], [r.CURV['all']['g']], [r.CURV['all']['sig']])
    white = float(1 - fit_all['A'][0])
    P = r.pipes['all']
    filt = wn.wiener_filters(tw['Ds'], tw['Df'], tw['f'], white, P.q2_um, P.S, r.dt, r.cfg.n_frames, r.cfg.hp_w)
    M0 = R0['movies']
    for k, v in (('D_slow', tw['Ds']), ('D_fast', tw['Df']), ('f_fast', tw['f']), ('white', white),
                 ('purity_slow', filt['purity_slow']), ('purity_fast', filt['purity_fast'])):
        _cmp(rows, f'Wiener {k}', v, M0[k], rtol)
    # DDM Gamma(q) from the T4 per-ring fits
    gq = ddm_.gamma_q(R0['DDM']['rows'], r.cfg.taus, r.dt, log=lambda *a: None)
    for lab in ('slow', 'fast'):
        for k in ('nu', 'se_nu', 'D', 'k', 'k_share_at_q9'):
            _cmp(rows, f'DDM {lab} {k}', gq[lab][k], R0['DDM'][lab][k], rtol)
        _cmp(rows, f'DDM {lab} verdict', gq[lab]['verdict'], R0['DDM'][lab]['verdict'], rtol)
    n_bad = sum(not x[3] for x in rows)
    lines = ['| quantity | this run | T4 run | match |', '|---|---|---|---|']
    fmt = lambda x: x if isinstance(x, str) else f'{x:.6g}'  # noqa: E731
    lines += [f'| {n} | {fmt(a)} | {fmt(b)} | {"ok" if ok else "**DIFF**"} |' for n, a, b, ok in rows]
    lines += ['', f'{len(rows) - n_bad}/{len(rows)} quantities match the T4 run (rtol {rtol:g}).']
    txt = '\n'.join(lines)
    open(os.path.join(out, 'verify_t4.md'), 'w').write(txt)
    log(txt)
    return n_bad == 0, rows

