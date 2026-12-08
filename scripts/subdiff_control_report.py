"""Summarise sim_results.json of subdiff_contin_control.py: tables (markdown) + SVG/PNG figures.

    python scripts/subdiff_control_report.py docs/subdiff_control_2026-12-08
    node scripts/svg2png.js docs/subdiff_control_2026-12-08/*.svg
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import subdiff_contin_control as sc  # noqa: E402
from svgplot import Figure, PAL  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else 'docs/subdiff_control_2026-12-08'
d = json.load(open(os.path.join(OUT, 'sim_results.json')))
meta, res = d['meta'], d['results']
D = np.array(meta['D_um'])
WIN = (0.09, 100.0)            # "physical" window: excludes the grid-edge bins and the ~380 fast-edge bump
REAL = dict(slow=0.255, fast=5.12)   # D9 high-passed, filtered nucleus (test_results_2026-11-21.md)


def win_peaks(run):
    pk = np.array(run['peaks']); ms = np.array(run['peak_mass'])
    m = (pk >= WIN[0]) & (pk <= WIN[1])
    return pk[m], ms[m]


def signature(r, pipe='hp'):
    """Does this CONTIN result look like the real one (two separated, lambda-stable peaks ~20x apart)?"""
    x = r[pipe]
    per = [win_peaks(q) for q in x['runs']]
    n = [len(p) for p, _ in per]
    two_all = all(k == 2 for k in n)
    stable = two_all and all(np.all(np.abs(np.log10(per[i][0]) - np.log10(per[0][0])) <= 0.3) for i in range(3))
    best = min(x['runs'], key=lambda q: q['resid'])
    pk, ms = win_peaks(best)
    if len(pk) >= 2:
        o = np.argsort(ms)[::-1][:2]
        lo, hi = sorted(pk[o])
        ratio = hi / lo
        m_lo, m_hi = (ms[o][np.argsort(pk[o])])
        pk_share = m_hi / (m_lo + m_hi)
    else:
        lo = hi = ratio = pk_share = np.nan
    # valley depth between the two main peaks at lambda = 1e-3
    q = x['runs'][1]; p = np.array(q['p'])
    valley = np.nan
    if ratio == ratio:
        i0, i1 = np.searchsorted(D, lo), np.searchsorted(D, hi)
        if i1 - i0 > 2:
            valley = p[i0:i1 + 1].min() / max(min(p[max(i0 - 1, 0):i0 + 2].max(), p[i1 - 1:i1 + 2].max()), 1e-30)
    ratio_ok = ratio == ratio and 10 <= ratio <= 60
    ours = bool(two_all and stable and ratio_ok and (valley == valley and valley < 0.1)
                and pk_share == pk_share and pk_share >= 0.2)
    return dict(n=n, pk_share=pk_share, two_all=two_all, stable=stable, lo=lo, hi=hi, ratio=ratio, valley=valley,
                ours=ours, fast_share=x['best_fast_share'], verdict=x['verdict'],
                resid_over_noise=x['resid_best'] / max(x['noise'], 1e-12),
                fast_edge=best['fast_edge'], slow_edge=best['slow_edge'], white=best['white'],
                n_all=x['n_peaks'])


by = {}
for r in res:
    by.setdefault(r['name'], []).append(r)
base = [k for k in by if not k.startswith('scan')]
scan = [k for k in by if k.startswith('scan')]

# ───────── model comparison on the high-passed curves (true per-tau sigma from the seed ensemble) ─────────
K_hp = sc.kernels()['hp'][0]
tabf = np.load(os.path.join(OUT, 'subdiff_table_hp.npz'))
sc._SUBGRID['hp'] = (tabf['alphas'], tabf['Ks'], tabf['tab'])
mc = {}
for k in base:
    G = np.array([r['hp']['g'] for r in by[k]])
    sig = G.std(0, ddof=1)
    rows = []
    for g in G:
        f2 = sc.fit_twopop(g, K_hp, sig)
        f1 = sc.fit_subdiff(g, 'hp', sig)
        n = len(g)
        bic2 = f2['chi2'] + 4 * math.log(n)
        bic1 = f1['chi2'] + 3 * math.log(n)
        rows.append(dict(chi2_two=f2['chi2'], chi2_sub=f1['chi2'], dBIC=bic1 - bic2,
                         rms_two=f2['rms'], rms_sub=f1['rms'], alpha=f1['alpha'],
                         Ds=f2['Ds'], Df=f2['Df'], noise=float(np.sqrt((sig ** 2).mean()))))
    mc[k] = rows
    print(f'{k:40s} chi2 two-pop {np.median([r["chi2_two"] for r in rows]):8.1f}  '
          f'single-subdiff {np.median([r["chi2_sub"] for r in rows]):8.1f}  '
          f'dBIC(sub - two) median {np.median([r["dBIC"] for r in rows]):8.1f}')

# ───────── tables ─────────
L = []
L.append('| 模擬（真值） | 種子 | λ=1e‑4/1e‑3/1e‑2 視窗內峰數（中位） | 三個 λ 都剛好 2 峰 | 峰位穩定 | 主峰 D（慢, 快）µm²/s | 快/慢比 | 快峰質量佔兩峰 | 峰間深谷 | **像我們的雙峰** | notebook 判定 |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|')
summ = {}
for k in base:
    sg = [signature(r) for r in by[k]]
    summ[k] = sg
    nmed = '/'.join(str(int(np.median([s['n'][i] for s in sg]))) for i in range(3))
    f = lambda key: np.nanmedian([s[key] for s in sg])
    vd = {}
    for s in sg:
        vd[s['verdict']] = vd.get(s['verdict'], 0) + 1
    L.append(f'| {k} | {len(sg)} | {nmed} | {sum(s["two_all"] for s in sg)}/{len(sg)} | '
             f'{sum(s["stable"] for s in sg)}/{len(sg)} | {f("lo"):.2g}, {f("hi"):.2g} | {f("ratio"):.0f}× | '
             f'{f("pk_share"):.2f} | {sum((s["valley"] == s["valley"]) and s["valley"] < 0.1 for s in sg)}/{len(sg)} | '
             f'**{sum(s["ours"] for s in sg)}/{len(sg)}** | {", ".join(f"{a} {b}" for a, b in vd.items())} |')
table_main = '\n'.join(L)

L = ['| 模擬（真值） | 單一 subdiff 擬合 χ²（中位） | 雙族群擬合 χ²（中位） | ΔBIC = BIC(單一) − BIC(雙)（中位） | 單一 subdiff rms / 噪聲 | 雙族群 rms / 噪聲 |',
     '|---|---|---|---|---|---|']
for k in base:
    rows = mc[k]
    md = lambda key: np.median([r[key] for r in rows])
    L.append(f'| {k} | {md("chi2_sub"):.1f} | {md("chi2_two"):.1f} | {md("dBIC"):+.1f} | '
             f'{np.median([r["rms_sub"] / r["noise"] for r in rows]):.2f} | {np.median([r["rms_two"] / r["noise"] for r in rows]):.2f} |')
table_mc = '\n'.join(L)

# scan grid
alphas = sorted({float(k.split('a=')[1].split()[0]) for k in scan})
dss = sorted({float(k.split('D*1ms=')[1]) for k in scan})
grid = np.full((len(alphas), len(dss)), np.nan); gr_two = grid.copy(); gr_ratio = grid.copy(); gr_lo = grid.copy(); gr_hi = grid.copy(); gr_sh = grid.copy()
for k in scan:
    a = float(k.split('a=')[1].split()[0]); ds = float(k.split('D*1ms=')[1])
    sg = [signature(r) for r in by[k]]
    i, j = alphas.index(a), dss.index(ds)
    grid[i, j] = np.mean([s['ours'] for s in sg])
    gr_two[i, j] = np.mean([s['two_all'] for s in sg])
    gr_ratio[i, j] = np.nanmedian([s['ratio'] for s in sg]) if any(s['ratio'] == s['ratio'] for s in sg) else np.nan
    gr_lo[i, j] = np.nanmedian([s['lo'] for s in sg]) if any(s['lo'] == s['lo'] for s in sg) else np.nan
    gr_sh[i, j] = np.nanmedian([s['pk_share'] for s in sg]) if any(s['pk_share'] == s['pk_share'] for s in sg) else np.nan
    gr_hi[i, j] = np.nanmedian([s['hi'] for s in sg]) if any(s['hi'] == s['hi'] for s in sg) else np.nan
L = ['| α \\ D*(1 ms) | ' + ' | '.join(f'{x:g}' for x in dss) + ' |', '|---|' + '---|' * len(dss)]
for i, a in enumerate(alphas):
    L.append(f'| {a:g} | ' + ' | '.join(
        f'{grid[i, j] * 100:.0f}% (2峰 {gr_two[i, j] * 100:.0f}%; {gr_lo[i, j]:.2g}/{gr_hi[i, j]:.2g}, 快峰 {gr_sh[i, j]*100:.0f}%)' if gr_lo[i, j] == gr_lo[i, j]
        else f'{grid[i, j] * 100:.0f}% (2峰 {gr_two[i, j] * 100:.0f}%)' for j in range(len(dss))) + ' |')
table_scan = '\n'.join(L)
open(os.path.join(OUT, 'tables.md'), 'w').write('## main\n\n' + table_main + '\n\n## model comparison\n\n' + table_mc
                                                + '\n\n## scan\n\n' + table_scan + '\n')
json.dump(dict(summary={k: [{kk: (float(vv) if isinstance(vv, (float, np.floating)) else vv) for kk, vv in s.items()} for s in v] for k, v in summ.items()},
               model_comparison=mc, scan=dict(alphas=alphas, dss=dss, ours=grid.tolist(), two=gr_two.tolist(),
                                              lo=gr_lo.tolist(), hi=gr_hi.tolist(), ratio=gr_ratio.tolist())),
          open(os.path.join(OUT, 'summary.json'), 'w'), default=float)
print(table_main); print(); print(table_mc); print(); print(table_scan)

# ───────── Fig 1: P(D) per condition, all three lambdas, every seed (thin) ─────────
show = [k for k in base if 'het' not in k]
ncol = 3
nrow = math.ceil(len(show) / ncol)
W, H = 1260, 70 + nrow * 270
fig = Figure(W, H, 'Same iPSF-kernel CONTIN (high-passed, T_eff=3500, finite-T + nugget) on simulated single-population subdiffusion vs two populations')
for n, k in enumerate(show):
    r_, c_ = divmod(n, ncol)
    ax = fig.axes(70 + c_ * 400, 70 + r_ * 270, 340, 190, (0.048, 615), (0, 1.05), xlog=True,
                  title=k, xlabel='D [µm²/s]', ylabel='P(D) (norm.)' if c_ == 0 else '')
    ax.vspan(D[0], D[3], '#000', 0.10); ax.vspan(D[-4], D[-1], '#000', 0.10)
    ax.vline(REAL['slow'], '#c92a2a', '4,3', 1.2); ax.vline(REAL['fast'], '#c92a2a', '4,3', 1.2)
    for s, rr in enumerate(by[k][:8]):
        for li, (q, col) in enumerate(zip(rr['hp']['runs'], PAL)):
            p = np.array(q['p']); p = p / max(p.max(), 1e-30)
            ax.plot(D, p, col, 1.0, opacity=0.45, label=(f'λ={q["lam"]:.0e}' if s == 0 else None))
    sg = summ[k]
    ax.text(0.06, 0.98, f'"like ours": {sum(s["ours"] for s in sg)}/{len(sg)}', 10, color='#111')
    ax.render()
fig.note(70, H - 12, 'Red dashed: real-data D9 peaks (0.255, 5.1 µm²/s). Grey: grid-edge bins. 8 seeds × 3 λ shown per panel; '
         '"like ours" = 2 peaks in 0.09–100 µm²/s at all λ, stable (±0.3 dec), 10–60× apart, empty valley, fast peak ≥ 20% of the two-peak mass.', 11)
fig.save(os.path.join(OUT, 'fig1_PD_conditions.svg'))

# ───────── Fig 2: scan heat-map ─────────
fig = Figure(1120, 430, 'Scan of single subdiffusion (α, D*(1 ms)): share of seeds whose CONTIN looks like our two peaks')
ax = fig.axes(90, 70, 380, 300, (-0.5, len(dss) - 0.5), (-0.5, len(alphas) - 0.5), title='"like ours" (2 λ-stable peaks, 10–60×, valley, fast ≥20%)',
              xlabel='D*(1 ms) [µm²/s]', ylabel='α')
for i in range(len(alphas)):
    for j in range(len(dss)):
        v = grid[i, j]
        col = f'rgb({int(255 - 200 * v)},{int(255 - 120 * v)},{int(255 - 40 * v)})'
        ax.rect(j - 0.5, i - 0.5, j + 0.5, i + 0.5, col, f'{v * 100:.0f}%')
ax.render(xticks=list(range(len(dss))), xticklabels=[f'{x:g}' for x in dss], yticks=list(range(len(alphas))), yticklabels=[f'{a:g}' for a in alphas])
ax = fig.axes(570, 70, 520, 300, (-0.5, len(dss) - 0.5), (-0.5, len(alphas) - 0.5), title='main peaks slow/fast µm²/s (fast-peak mass share)',
              xlabel='D*(1 ms) [µm²/s]', ylabel='α')
for i in range(len(alphas)):
    for j in range(len(dss)):
        t = f'{gr_lo[i, j]:.2g}/{gr_hi[i, j]:.2g} ({gr_sh[i, j]*100:.0f}%)' if gr_lo[i, j] == gr_lo[i, j] else '1 peak'
        ax.rect(j - 0.5, i - 0.5, j + 0.5, i + 0.5, '#f1f3f5', t)
        
ax.render(xticks=list(range(len(dss))), xticklabels=[f'{x:g}' for x in dss], yticks=list(range(len(alphas))), yticklabels=[f'{a:g}' for a in alphas])
fig.note(90, 415, f'Real data (D9): 0.255 / 5.1 µm²/s (20×). Each cell: {len(by[scan[0]])} seeds, noise matched to the real ROI half-split noise.', 11)
fig.save(os.path.join(OUT, 'fig2_scan.svg'))

# ───────── Fig 3: model comparison: the two-population curve vs the best single subdiffusion ─────────
taus = np.array(meta['taus'])
fig = Figure(1000, 420, 'Can one subdiffusion reproduce a two-population curve? (high-passed pipeline, expected curves)')
g2 = np.array(meta['g_twopop_expected_hp'])
fm = meta['matched_fit']
tw = [k for k in base if k.startswith('twopop')][0]
sig = np.array([r['hp']['g'] for r in by[tw]]).std(0, ddof=1)
alphas_t, Ks_t, tab_t = sc._SUBGRID['hp']
i = int(np.argmin(np.abs(alphas_t - fm['alpha']))); j = int(np.argmin(np.abs(Ks_t[i] - fm['K'])))
gs = tab_t[i, j] * fm['A']
ax = fig.axes(80, 60, 380, 290, (1, 128), (min(g2.min(), gs.min()) - 0.03, 1.0), xlog=True,
              title='expected ROI curve G(τ)', xlabel='τ [frames, 0.2 ms]', ylabel='G(τ)')
ax.plot(taus, g2, PAL[0], 2, label='two populations (5 / 0.26, f=0.4)', marker=3)
ax.plot(taus, gs, PAL[1], 2, '5,3', label=f'best single subdiffusion (α={fm["alpha"]:.2f})', marker=3)
ax.render(xticks=[1, 10, 100])
z = (gs - g2) / sig
ax = fig.axes(560, 60, 380, 290, (1, 128), (min(z.min(), -3) - 1, max(z.max(), 3) + 1), xlog=True,
              title='difference in units of the per-τ noise σ', xlabel='τ [frames]', ylabel='(single − two) / σ')
ax.hline(0, '#444', None); ax.hline(2, '#aaa'); ax.hline(-2, '#aaa')
ax.plot(taus, z, PAL[1], 2, marker=3)
ax.render(xticks=[1, 10, 100])
mt = mc[tw]
fig.note(80, 400, f'On simulated two-population data: median ΔBIC(single − two) = {np.median([r["dBIC"] for r in mt]):+.0f}; '
         f'on matched single-subdiffusion data: {np.median([r["dBIC"] for r in mc[[k for k in base if "matched to data" in k][0]]]):+.0f} '
         '(positive favours two populations).', 11)
fig.save(os.path.join(OUT, 'fig3_model_comparison.svg'))
print('figures written')
