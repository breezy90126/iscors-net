"""Simulation controls (part A): can fBm, confined diffusion or binding/unbinding exchange produce the
real two-peak P(D) when run through the SAME D9 CONTIN?

Per condition and seed: per-pixel stationary Gaussian traces with autocovariance

    C(tau) = (1 - w) sum_q S(q) F(q, tau) + w delta_tau      (scalar iPSF spectrum, w = 12% white)

(circulant embedding, T = 5000 frames at 5 kHz), the pipeline's 'nor1' ROI curve (+ halves), the D9
drift high-pass (W = 1501, trimmed), and a pixel count chosen so that the half-split noise equals the
real whole-nucleus ROI (0.00227). Then CONTIN on the D9 kernel (finite-T + high-pass + nugget,
lambda in {1e-4, 1e-3, 1e-2}) and the 'looks like ours' signature (`contin.contin_signature`).
Every alternative is first fitted to the two-population curve ('matched' = hardest case), plus a
parameter scan. Traces, curves and the batched CONTIN run on the GPU when one is in use.

Note: this part keeps the D9 kernel of the one-shot diagnostics (no preprocessing high-pass in the
spectrum, q_eff = 9.02 rad/um), as in the T4 run.
"""
import json
import os
import time

import numpy as np

from . import ipsf_kernel as ik
from . import xpu
from .contin import contin_signature, invert_kernel_batch
from .models import Pipe, describe, fit_model, isf

# ── acquisition / optics (paper Methods; identical to the one-shot diagnostics D6/D9) ──
FRAME_RATE_HZ = 5000.0
DT = 1.0 / FRAME_RATE_HZ
RECON_TAUS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128)
T_REC = 5000
HP_W = 1501
CAM_PIXEL_NM, OBJ_NA, WAVELENGTH_NM, N_MEDIUM = 42.0, 1.49, 660.0, 1.38
IPSF_Z_NM = (-300, -150, 0, 150, 300)
BIN_FACTOR = 2
LAMBDAS = (1e-4, 1e-3, 1e-2)
SPLIT_D = 1.0              # um^2/s: slow | fast boundary used for the fast share
WHITE = 0.12               # white-noise share of the variance (real data: 0.10-0.16)
TARGET_NOISE = 0.00227     # half-split noise of the real whole-nucleus ROI curve
M_EMB = 1 << 14            # circulant-embedding length (>= 2 T)

TWOPOP = dict(kind='twopop', Df=5.0, Ds=0.26, f=0.4)


def ipsf_q2S():
    px = CAM_PIXEL_NM * 1e-9
    stack = ik.scalar_ipsf_stack([z * 1e-9 for z in IPSF_Z_NM], n_pix=256, pixel_size=px,
                                 wavelength=WAVELENGTH_NM * 1e-9, NA=OBJ_NA,
                                 n_medium=N_MEDIUM, geometry='transmission')
    return ik.ipsf_spectrum(stack, px, bin_factor=BIN_FACTOR, n_q2_bins=512)


Q2, S = ipsf_q2S()
Q2E = ik.effective_q2(Q2, S)
D_GRID = ik.d_grid(RECON_TAUS, DT, Q2E, n=80, pad=10.0)      # m^2/s
D_UM = D_GRID * 1e12


def acf_F(lags, model):
    """sum_q S(q) F(q, t) at integer lags (no white noise), C(0) = 1."""
    t = np.asarray(lags, float) * DT
    q2 = Q2 * 1e-12                                          # um^-2
    if model['kind'] == 'twopop':
        f = model['f']
        return (f * (np.exp(-np.outer(t * model['Df'], q2)) @ S)
                + (1 - f) * (np.exp(-np.outer(t * model['Ds'], q2)) @ S))
    if model['kind'] == 'brown':
        return np.exp(-np.outer(t * model['D'], q2)) @ S
    return isf(q2, t, model) @ S


def acf_full(model, L):
    c = (1 - WHITE) * acf_F(np.arange(L), model)
    c[0] += WHITE
    return c


_KCACHE = {}


def kernels():
    """D9 kernels for the full record and for one half: raw (no high-pass) and hp (W = HP_W)."""
    if not _KCACHE:
        Th = T_REC - 2 * (HP_W // 2)
        _KCACHE['raw'] = (ik.ipsf_kernel(RECON_TAUS, DT, Q2, S, D=D_GRID, T=T_REC)[0],
                          ik.ipsf_kernel(RECON_TAUS, DT, Q2, S, D=D_GRID, T=T_REC // 2)[0])
        _KCACHE['hp'] = (ik.ipsf_kernel(RECON_TAUS, DT, Q2, S, D=D_GRID, T=Th, highpass_W=HP_W)[0],
                         ik.ipsf_kernel(RECON_TAUS, DT, Q2, S, D=D_GRID, T=Th // 2, highpass_W=HP_W)[0])
    return _KCACHE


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


def d9_pipe():
    Th = T_REC - 2 * (HP_W // 2)
    return Pipe(RECON_TAUS, Th, DT, Q2, S, hp_W=HP_W)


def matched(kind, pipe=None):
    """The `kind` model whose expected D9 curve is closest to the two-population one (+12% white)."""
    pipe = pipe or d9_pipe()
    g = (1 - WHITE) * pipe.expected(TWOPOP)
    f = fit_model(kind, [pipe], [g], [np.full(len(g), TARGET_NOISE)])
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


# ───────────── traces + curves on the backend, CONTIN batched over all runs ─────────────
def _roi_sums(x, taus):
    """x (n, T) on the backend -> (num (ntau,), den) of the ROI 'nor1' curve (sum over px)."""
    dx = x - x.mean(1, keepdims=True)
    T = dx.shape[1]
    den = float((dx * dx).mean(1).sum())
    return np.array([float((dx[:, :T - k] * dx[:, k:]).mean(1).sum()) for k in taus]), den


def _highpass_rows(x, W):
    """Centred boxcar high-pass along axis 1 (shrinking at the edges), = ik.highpass_video_."""
    X = xpu.xp()
    m = W // 2
    T = x.shape[1]
    t = np.arange(T)
    lo = xpu.asxp(np.clip(t - m, 0, T)); hi = xpu.asxp(np.clip(t + m + 1, 0, T))
    cs = X.concatenate([X.zeros((x.shape[0], 1)), X.cumsum(x, 1)], 1)
    return x - (cs[:, hi] - cs[:, lo]) / (hi - lo).astype(np.float64)


def curves_batched(model, seed, npix, chunk=512):
    """npix Gaussian traces (circulant embedding) -> ROI curve + halves, raw and D9 high-passed + trimmed.
    Accumulated over pixel chunks so the traces never sit in memory at once."""
    X = xpu.xp()
    M, T, W, taus = M_EMB, T_REC, HP_W, RECON_TAUS
    c = acf_full(model, M // 2 + 1)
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


def _summary(p):
    return ik.spectrum_summary(p, D_UM)


def _contin_post(g, g1, g2, Kf, ps):
    """Bookkeeping of one curve, given the inverted spectra ps[i] = (p, nug, p1, p2) per lambda."""
    runs = []
    for lam, (p, nug, p1, p2) in zip(LAMBDAS, ps):
        sm, s1, s2 = (_summary(x) for x in (p, p1, p2))
        tot = p.sum()
        runs.append(dict(lam=lam, p=p, nug=float(nug), s=sm, resid=float(np.sqrt(((Kf @ p - g) ** 2).mean())),
                         fast_share=float(p[D_UM >= SPLIT_D].sum() / max(tot, 1e-30)),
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


def run_batched(jobs, log=print):
    """All jobs: curves (GPU if available), then CONTIN batched per (pipeline, lambda, record)."""
    t0 = time.time()
    cur = []
    for i, (n, m, seed, npix) in enumerate(jobs):
        cur.append(curves_batched(m, seed, npix))
        if i % 20 == 19:
            log(f'    curves {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)')
    K = kernels()
    res = [dict(name=j[0], seed=j[2]) for j in jobs]
    for pipe, pi in (('raw', 0), ('hp', 1)):
        Kf, Kh = K[pipe]
        G = np.array([c[pi][0] for c in cur]); G1 = np.array([c[pi][1] for c in cur]); G2 = np.array([c[pi][2] for c in cur])
        inv = []
        for lam in LAMBDAS:
            P, nug = invert_kernel_batch(G, Kf, lam)
            P1, _ = invert_kernel_batch(G1, Kh, lam)
            P2, _ = invert_kernel_batch(G2, Kh, lam)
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
                           resid=r['resid'], main=list(main_peaks(r)), p=r['p'].tolist())
                      for r in c['runs']],
                best_main=list(main_peaks(best)), best_fast_share=best['fast_share'])
    return res


def calibrate_npix_batched(model, seed=123):
    """Independent pixels that give the real half-split noise for this model's dynamics."""
    nz = []
    for k in range(4):
        (g, g1, g2), _ = curves_batched(model, seed * 10 + k, 600)
        nz.append(np.sqrt(((g1 - g2) ** 2).mean()) / 2)
    return int(round(600 * (float(np.mean(nz)) / TARGET_NOISE) ** 2))


def run_all(out, seeds=12, scan_seeds=4, quick=False, log=print):
    """Every condition x seed; returns (table, results) and writes out/partA_contin_control.json."""
    t0 = time.time()
    conds, scan, meta = conditions(quick)
    for k, v in meta.items():
        log(f'  {k:18s}: {v["text"]}   (rms vs two-pop curve = {v["rms_over_noise"]:.2f} x real noise)')
    npix = {}
    for n, m in list(conds.items()) + list(scan.items()):
        npix[n] = int(np.clip(calibrate_npix_batched(m), 100, 20000))
    kernels()
    jobs = [(n, m, 1000 * i + s, npix[n]) for i, (n, m) in enumerate(conds.items()) for s in range(seeds)]
    jobs += [(n, m, 700000 + 1000 * i + s, npix[n]) for i, (n, m) in enumerate(scan.items())
             for s in range(scan_seeds)]
    log(f'  {len(jobs)} simulations batched, {xpu.info()} ...')
    res = run_batched(jobs, log=log)
    log(f'  done ({time.time() - t0:.0f}s)')
    allc = dict(conds, **scan)
    table = []
    for n, m in allc.items():
        rs = [r for r in res if r['name'] == n]
        sg = [contin_signature(r['hp']['runs'], D_UM) for r in rs]
        med = lambda key: float(np.nanmedian([s[key] for s in sg])) if sg else np.nan  # noqa: E731
        table.append(dict(name=n, model=describe(m), seeds=len(rs), ours=sum(s['ours'] for s in sg),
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
