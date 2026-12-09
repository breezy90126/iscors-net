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
from utils import xpu  # noqa: E402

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


# ───────────── batched path: traces + curves on the GPU (or numpy), CONTIN batched over all runs ─────────────
def _roi_sums(x, taus):
    """x (n, T) on the backend -> (num (ntau,), den) of the ROI 'nor1' curve (sum over px)."""
    dx = x - x.mean(1, keepdims=True)
    T = dx.shape[1]
    den = float((dx * dx).mean(1).sum())
    return np.array([float((dx[:, :T - k] * dx[:, k:]).mean(1).sum()) for k in taus]), den


def _highpass_rows(x, W):
    X = xpu.xp()
    m = W // 2
    T = x.shape[1]
    t = np.arange(T)
    lo = xpu.asxp(np.clip(t - m, 0, T)); hi = xpu.asxp(np.clip(t + m + 1, 0, T))
    cs = X.concatenate([X.zeros((x.shape[0], 1)), X.cumsum(x, 1)], 1)
    return x - (cs[:, hi] - cs[:, lo]) / (hi - lo).astype(np.float64)


def curves_batched(model, seed, npix, chunk=512):
    """Same estimator as sc.gp_traces + sc.pipeline_curves (traces drawn by circulant embedding, ROI
    curve = sum C_hat / sum C_hat(0), halves, D9 high-pass + trim), accumulated over pixel chunks so the
    traces never sit in memory at once. Statistically identical to sc.run_one (different random draws)."""
    X = xpu.xp()
    M, T, W, taus = sc.M_EMB, sc.T_REC, sc.HP_W, sc.RECON_TAUS
    c = sc.acf_full(model, M // 2 + 1)
    r = np.r_[c[:M // 2 + 1], c[1:M // 2][::-1]]
    lam = xpu.asxp(np.clip(np.fft.fft(r).real, 0, None))
    rng = xpu.rng(seed)
    h = T // 2
    acc = {k: [np.zeros(len(taus)), 0.0] for k in ('r', 'r1', 'r2', 'h', 'h1', 'h2')}
    done = 0
    while done < npix:
        m = min(chunk, npix - done)
        nz = (m + 1) // 2
        z = rng.standard_normal((nz, M)) + 1j * rng.standard_normal((nz, M))
        y = X.fft.fft(X.sqrt(lam / M) * z, axis=1)
        x = X.concatenate([y.real[:, :T], y.imag[:, :T]], 0)[:m]
        xh = _highpass_rows(x, W)[:, W // 2:T - W // 2]
        hh = xh.shape[1] // 2
        for k, seg in (('r', x), ('r1', x[:, :h]), ('r2', x[:, h:]),
                       ('h', xh), ('h1', xh[:, :hh]), ('h2', xh[:, hh:])):
            n_, d_ = _roi_sums(seg, taus)
            acc[k][0] += n_; acc[k][1] += d_
        done += m
    xpu.free_mem()
    g = {k: v[0] / v[1] for k, v in acc.items()}
    return (g['r'], g['r1'], g['r2']), (g['h'], g['h1'], g['h2'])


def _contin_post(g, g1, g2, Kf, ps):
    """sc.contin's bookkeeping, given the inverted spectra ps[i] = (p, nug, p1, p2) per lambda."""
    runs = []
    for lam, (p, nug, p1, p2) in zip(sc.LAMBDAS, ps):
        sm, s1, s2 = (ik_summary(x) for x in (p, p1, p2))
        tot = p.sum()
        runs.append(dict(lam=lam, p=p, nug=float(nug), s=sm, resid=float(np.sqrt(((Kf @ p - g) ** 2).mean())),
                         fast_share=float(p[sc.D_UM >= sc.SPLIT_D].sum() / max(tot, 1e-30)),
                         halves_same=len(s1['peak_D']) == len(s2['peak_D']) == len(sm['peak_D'])))
    noise = float(np.sqrt(((g1 - g2) ** 2).mean()) / 2.0)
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


def ik_summary(p):
    return sc.ik.spectrum_summary(p, sc.D_UM)


def run_batched(jobs, log=print):
    """All jobs: curves (GPU if available), then CONTIN batched per (pipeline, lambda, record)."""
    t0 = time.time()
    cur = []
    for i, (n, m, seed, npix) in enumerate(jobs):
        cur.append(curves_batched(m, seed, npix))
        if i % 20 == 19:
            log(f'    curves {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)')
    K = sc.kernels()
    res = [dict(name=j[0], seed=j[2]) for j in jobs]
    for pipe, pi in (('raw', 0), ('hp', 1)):
        Kf, Kh = K[pipe]
        G = np.array([c[pi][0] for c in cur]); G1 = np.array([c[pi][1] for c in cur]); G2 = np.array([c[pi][2] for c in cur])
        inv = []
        for lam in sc.LAMBDAS:
            P, nug = ts.invert_kernel_batch(G, Kf, lam)
            P1, _ = ts.invert_kernel_batch(G1, Kh, lam)
            P2, _ = ts.invert_kernel_batch(G2, Kh, lam)
            inv.append((P, nug, P1, P2))
        log(f'    CONTIN {pipe} done ({time.time() - t0:.0f}s)')
        for i in range(len(jobs)):
            c = _contin_post(G[i], G1[i], G2[i], Kf, [(P[i], nug[i], P1[i], P2[i]) for P, nug, P1, P2 in inv])
            best = min(c['runs'], key=lambda r: r['resid'])
            res[i][pipe] = dict(
                g=G[i].tolist(), g1=G1[i].tolist(), g2=G2[i].tolist(),
                noise=c['noise'], verdict=c['verdict'], n_peaks=c['n_peaks'], stable=c['stable'],
                resid_best=c['resid_best'], best_lam=c['best_lam'],
                runs=[dict(lam=r['lam'], white=r['nug'], peaks=r['s']['peak_D'].tolist(),
                           peak_mass=r['s']['peak_mass'], slow_edge=r['s']['slow_edge_frac'],
                           fast_edge=r['s']['fast_edge_frac'], fast_share=r['fast_share'],
                           resid=r['resid'], main=list(sc.main_peaks(r)), p=r['p'].tolist())
                      for r in c['runs']],
                best_main=list(sc.main_peaks(best)), best_fast_share=best['fast_share'])
    return res


def calibrate_npix_batched(model, seed=123):
    nz = []
    for k in range(4):
        (g, g1, g2), _ = curves_batched(model, seed * 10 + k, 600)
        nz.append(np.sqrt(((g1 - g2) ** 2).mean()) / 2)
    return int(round(600 * (float(np.mean(nz)) / sc.TARGET_NOISE) ** 2))


def run_all(out, seeds=12, scan_seeds=4, procs=2, quick=False, log=print, batched=None):
    """batched=None: batched path when a GPU is in use, the original per-run Pool otherwise."""
    if batched is None:
        batched = xpu.on_gpu()
    t0 = time.time()
    conds, scan, meta = conditions(quick)
    for k, v in meta.items():
        log(f'  {k:18s}: {v["text"]}   (rms vs two-pop curve = {v["rms_over_noise"]:.2f} x real noise)')
    npix = {}
    for n, m in list(conds.items()) + list(scan.items()):
        npix[n] = int(np.clip(calibrate_npix_batched(m) if batched else sc.calibrate_npix(m)[0], 100, 20000))
    sc.kernels()
    jobs = [(n, m, 1000 * i + s, npix[n]) for i, (n, m) in enumerate(conds.items()) for s in range(seeds)]
    jobs += [(n, m, 700000 + 1000 * i + s, npix[n]) for i, (n, m) in enumerate(scan.items())
             for s in range(scan_seeds)]
    log(f'  {len(jobs)} simulations ' + ('batched, ' + xpu.info() if batched else f'on {procs} processes') + ' ...')
    if batched:
        res = run_batched(jobs, log=log)
    elif procs > 1:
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
