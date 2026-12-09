"""Part A of the two-stage-decay controls: do CONFINED diffusion and BINDING/UNBINDING exchange
(and, again, fBm) come out of the D9 iPSF-kernel CONTIN looking like the real fast/slow two peaks?

Exactly the per-pixel Gaussian-process simulation of scripts/subdiff_contin_control.py (same iPSF,
T, estimator, drift high-pass, half-split noise matched to the real ROI, lambda scan), with the model
library of utils/twostage.py plugged in. 'Looks like ours' = utils.twostage.contin_signature.

    python scripts/twostage_contin_control.py --out docs/twostage_q_test_2026-12-09 --quick
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import subdiff_contin_control as sc  # noqa: E402
import utils.twostage as ts  # noqa: E402

_acf_F_orig = getattr(sc, '_acf_F_orig', sc.acf_F)     # survive importlib.reload
sc._acf_F_orig = _acf_F_orig


def _acf_F(lags, model):
    if model['kind'] in ('confined', 'exchange', 'fbm'):
        return ts.isf(sc.Q2 * 1e-12, np.asarray(lags, float) * sc.DT, model) @ sc.S
    return _acf_F_orig(lags, model)


sc.acf_F = _acf_F                      # sc.acf_full / gp_traces now know every model

TWOPOP = dict(kind='twopop', Df=5.0, Ds=0.26, f=0.4)


def d9_pipe():
    Th = sc.T_REC - 2 * (sc.HP_W // 2)
    return ts.Pipe(sc.RECON_TAUS, Th, sc.DT, sc.Q2, sc.S, hp_W=sc.HP_W)


def matched(kind, pipe=None):
    """The `kind` model whose expected D9 curve is closest to the two-population one (+12% white)."""
    pipe = pipe or d9_pipe()
    g = (1 - sc.WHITE) * pipe.expected(TWOPOP)
    f = ts.fit_model(kind, [pipe], [g], [np.full(len(g), sc.TARGET_NOISE)])
    return f['model'], f


def conditions(quick=False):
    pipe = d9_pipe()
    conds, meta = {'twopop (control)': TWOPOP}, {}
    for k in ('fbm', 'confined', 'exchange'):
        m, f = matched(k, pipe)
        conds[f'{k} matched'] = m
        meta[f'{k} matched'] = dict(text=f['text'], rms_over_noise=f['rms_over_noise'][0])
    scan = {}
    sig = (0.04, 0.16) if quick else (0.04, 0.08, 0.16)
    for s_ in sig:
        for dc in (1.0, 5.0):
            for dl in (0.03, 0.26):
                scan[f'confined s={s_ * 1e3:.0f}nm Dc={dc} DL={dl}'] = dict(kind='confined', sigma=s_, Dc=dc, DL=dl)
    koffs = (3.0, 30.0) if quick else (3.0, 10.0, 30.0, 100.0)
    for koff in koffs:
        for b in (0.4, 0.6):
            scan[f'exchange koff={koff:g} bound={b}'] = dict(kind='exchange', Df=5.0, Db=1e-4,
                                                             kon=koff * b / (1 - b), koff=koff)
    return conds, scan, meta


def run_all(out, seeds=12, scan_seeds=4, procs=2, quick=False, log=print):
    t0 = time.time()
    conds, scan, meta = conditions(quick)
    for k, v in meta.items():
        log(f'  {k:18s}: {v["text"]}   (rms vs two-pop curve = {v["rms_over_noise"]:.2f} x real noise)')
    npix = {}
    for n, m in list(conds.items()) + list(scan.items()):
        npix[n] = int(np.clip(sc.calibrate_npix(m)[0], 100, 20000))
    sc.kernels()
    jobs = [(n, m, 1000 * i + s, npix[n]) for i, (n, m) in enumerate(conds.items()) for s in range(seeds)]
    jobs += [(n, m, 700000 + 1000 * i + s, npix[n]) for i, (n, m) in enumerate(scan.items())
             for s in range(scan_seeds)]
    log(f'  {len(jobs)} simulations on {procs} processes ...')
    if procs > 1:
        with Pool(procs) as pool:
            res = pool.map(sc.run_one, jobs)
    else:
        res = [sc.run_one(j) for j in jobs]
    log(f'  done ({time.time() - t0:.0f}s)')
    allc = dict(conds, **scan)
    table = []
    for n, m in allc.items():
        rs = [r for r in res if r['name'] == n]
        sg = [ts.contin_signature(r['hp']['runs'], sc.D_UM) for r in rs]
        med = lambda key: float(np.nanmedian([s[key] for s in sg])) if sg else np.nan
        table.append(dict(name=n, model=ts.describe(m), seeds=len(rs), ours=sum(s['ours'] for s in sg),
                          two_all=sum(s['two_all'] for s in sg), slow=med('slow'), fast=med('fast'),
                          fast_share=med('fast_share'), scan=n in scan))
    os.makedirs(out, exist_ok=True)
    json.dump(dict(table=table, meta=meta, npix=npix,
                   results=[dict(name=r['name'], seed=r['seed'], hp=dict(
                       g=r['hp']['g'], noise=r['hp']['noise'], verdict=r['hp']['verdict'],
                       runs=[dict(lam=q['lam'], peaks=q['peaks'], peak_mass=q['peak_mass'], p=q['p'],
                                  resid=q['resid']) for q in r['hp']['runs']])) for r in res]),
              open(os.path.join(out, 'partA_contin_control.json'), 'w'))
    return table, res


def judge_partA(table, mimic_matched=0.25, mimic_scan=0.5, control_min=0.4):
    """Per family: can it produce 'our' CONTIN signature?"""
    rate = {t['name']: t['ours'] / max(t['seeds'], 1) for t in table}
    out = {'positive control (two pops) reproduces the signature': (
        'PASS' if rate.get('twopop (control)', 0) >= control_min else 'FAIL')}
    for fam in ('fbm', 'confined', 'exchange'):
        rm = rate.get(f'{fam} matched', 0.0)
        rs = max([rate[t['name']] for t in table if t['scan'] and t['name'].startswith(fam)] or [0.0])
        mimic = rm >= mimic_matched or rs >= mimic_scan
        out[f'{fam}: cannot mimic the two-peak signature'] = 'FAIL (can mimic)' if mimic else 'PASS'
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/twostage_q_test_2026-12-09')
    ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--scan_seeds', type=int, default=4)
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    tab, _ = run_all(a.out, a.seeds, a.scan_seeds, a.procs, a.quick)
    for t in tab:
        print(f"{t['name']:40s} like-ours {t['ours']}/{t['seeds']}  2 peaks {t['two_all']}/{t['seeds']}  "
              f"slow {t['slow']:.3g} fast {t['fast']:.3g} share {t['fast_share']:.2f}")
    for k, v in judge_partA(tab).items():
        print(f'{k:55s} {v}')
