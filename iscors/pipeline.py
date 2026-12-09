"""End-to-end analysis of the Zenodo iSCORS COBRI movie, one step per method of `Run`.

    from iscors.pipeline import Config, Run
    r = Run(Config(out_dir='out'))
    r.run_all()                      # or the steps one by one (the notebook does that)

Order (= the inference chain of the summary document):
  setup        iPSF spectrum, one kernel `Pipe` per q band, GPU check
  controls     A  fBm / confined / exchange through the D9 CONTIN: can they make our two peaks?
  qtest_sim    B0 the q test on synthetic movies of every model (does it tell them apart?)
  load         Zenodo movie -> 2x2 binning -> /temporal median -> /sigma=4 px blur; nucleus mask
  qtest_real   B  four q bands: CONTIN per band, per-band two-population fits, joint fits (Q1-Q4),
                  plus the extended joint fits (two pops + q-independent rate, Gamma ~ q^nu)
  whole_pd     C/D9 whole-nucleus P(D) (CONTIN on the finite-T + drift + white-noise kernel) and the
                  five-model comparison on the whole-nucleus curve
  wiener       D11 Wiener slow / fast bands from the joint fit, fast-fraction map, movies
  ddm          DDM: Gamma(q) per |q| ring without the iPSF model
  summary      summary.md / results.json, zip of out_dir
Every step logs to out_dir/log.txt and writes its figures to out_dir.
"""
import dataclasses
import gc
import json
import math
import os
import shutil
import sys
import time

import numpy as np

from . import contin as ct
from . import controls as ctl
from . import ddm as ddm_
from . import ipsf_kernel as ik
from . import models as md
from . import movie as mv
from . import qtest as qt
from . import wiener as wn
from . import xpu

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclasses.dataclass
class Config:
    out_dir: str = 'iscors_out'
    quick: bool = False                # ~10 min smoke run: fewer seeds, small synthetic movies
    use_gpu: bool = True               # False: force the CPU (numpy) path; True: GPU if CuPy + CUDA are there
    procs: int = 0                     # CPU processes for the model fits (0 = os.cpu_count())
    # data
    video_path: str = ''               # a local COBRI tif; '' = download the Zenodo zip
    data_zip: str = 'data_cache/iSCORS_map_analysis.zip'
    cache_zip: str = ''                # e.g. a Google Drive copy of the zip
    extract_dir: str = 'data_cache/real_data'
    mask_path: str = os.path.join(REPO_DIR, 'data', 'condensation_mask.tif')
    n_frames: int = 5000
    start_frame: int = 0
    bin_factor: int = 2
    # acquisition / optics (paper Methods)
    frame_rate_hz: float = 5000.0
    cam_pixel_nm: float = 42.0
    na: float = 1.49
    wavelength_nm: float = 660.0
    n_medium: float = 1.38
    geometry: str = 'transmission'
    ipsf_z_nm: tuple = (-300, -150, 0, 150, 300)
    ipsf_npz: str = ''                 # measured / vector iPSF stack (ipsf[nz,H,W], z, pixel_size); '' = scalar
    pre_sigma_px: float = 4.0          # preprocessing blur -> spatial high-pass in every kernel
    hp_w: int = 1501                   # D9 drift high-pass (centred boxcar, frames)
    # lags, CONTIN
    recon_taus: tuple = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128)
    taus: tuple = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
    lambdas: tuple = (1e-4, 1e-3, 1e-2)
    # q bands: (name, centre, width) Gaussian annuli in |q| (rad/um); 'all' = no band filter
    bands: tuple = (('all', None, None), ('q5.5', 5.5, 1.0), ('q7.5', 7.5, 1.0), ('q9.5', 9.5, 1.0),
                    ('q11.5', 11.5, 1.0))
    erode_px: int = 20                 # band ROI = nucleus eroded by this (band filters mix ~1 um)
    n_side: int = 4                    # 4x4 spatial blocks for the jackknife noise
    # simulations
    a_seeds: int = 12
    a_scan_seeds: int = 4
    sim_n: int = 160
    sim_seeds: int = 2
    sim_white: float = 0.12
    # Wiener movies
    vid_sub: int = 10
    vid_win: int = 500
    vid_step: int = 50
    vid_fps: int = 20
    make_movies: bool = True
    plots: bool = True                 # False: no figures (no matplotlib needed for the fits)

    def __post_init__(self):
        if self.quick:
            self.a_seeds, self.a_scan_seeds, self.sim_n, self.sim_seeds = 3, 1, 96, 1


TWOPOP = dict(kind='twopop', Df=5.0, Ds=0.26, f=0.4)
REAL_D9 = dict(slow=0.255, fast=5.12)          # D9 peaks of the one-shot diagnostics (reference lines)


def _json_default(o):
    if hasattr(o, 'tolist'):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    return str(o)


def _in_notebook():
    return 'IPython' in sys.modules and 'ipykernel' in sys.modules


def _plt():
    import matplotlib
    if not _in_notebook():
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


class Run:
    def __init__(self, cfg=None, **kw):
        self.cfg = cfg or Config(**kw)
        c = self.cfg
        self.procs = c.procs or os.cpu_count() or 1
        self.dt = 1.0 / c.frame_rate_hz
        os.makedirs(c.out_dir, exist_ok=True)
        self._log = open(os.path.join(c.out_dir, 'log.txt'), 'a')
        self.R = dict(config=dataclasses.asdict(c))
        self.bnames = [b[0] for b in c.bands if b[1] is not None]
        self.VP = None

    # ───────────── helpers ─────────────
    def log(self, *a):
        s = ' '.join(str(x) for x in a)
        print(s)
        self._log.write(s + '\n'); self._log.flush()

    def savefig(self, name):
        plt = _plt()
        fn = os.path.join(self.cfg.out_dir, name)
        plt.savefig(fn, dpi=130, bbox_inches='tight')
        if _in_notebook():
            plt.show()
        plt.close('all')
        self.log('[fig]', fn)

    def save(self):
        json.dump(self.R, open(os.path.join(self.cfg.out_dir, 'results.json'), 'w'), indent=1, default=_json_default)

    # ───────────── setup ─────────────
    def setup(self):
        c = self.cfg
        xpu.set_gpu(c.use_gpu)
        px_m = c.cam_pixel_nm * 1e-9
        if c.ipsf_npz:
            stack, _, px_m = ik.load_ipsf_npz(c.ipsf_npz)
        else:
            stack = ik.scalar_ipsf_stack([z * 1e-9 for z in c.ipsf_z_nm], n_pix=256, pixel_size=px_m,
                                         wavelength=c.wavelength_nm * 1e-9, NA=c.na, n_medium=c.n_medium,
                                         geometry=c.geometry)
        self.px_m = px_m
        self.Q2X, self.SX = ik.ipsf_spectrum(stack, px_m, bin_factor=c.bin_factor)
        self.pix_bin_m = px_m * c.bin_factor
        self.T_eff = c.n_frames - 2 * (c.hp_w // 2)
        self.bspec = mv.band_spectra(self.Q2X, self.SX, list(c.bands), c.pre_sigma_px, self.pix_bin_m)
        self.pipes = {n: md.Pipe(c.taus, self.T_eff, self.dt, q, s, hp_W=c.hp_w) for n, q, s in self.bspec}
        self.D_um = ik.d_grid(c.taus, self.dt, self.pipes['all'].q2_eff_um * 1e12, n=80, pad=10.0) * 1e12
        self.opt = dict(cam_px_m=px_m, bin_factor=c.bin_factor, wavelength=c.wavelength_nm * 1e-9, NA=c.na,
                        n_medium=c.n_medium, z_list=[z * 1e-9 for z in c.ipsf_z_nm], geometry=c.geometry)
        for n in self.pipes:
            self.log(f'band {n:>6s}: q_eff = {math.sqrt(self.pipes[n].q2_eff_um):.2f} rad/um')
        self.log(f'(without the preprocessing high-pass the all-q q_eff would be '
                 f'{math.sqrt(ik.effective_q2(self.Q2X, self.SX)) * 1e-6:.2f}; the one-shot D9 used that, so absolute D '
                 'here are ~(ratio)^2 lower)')
        self.R['config']['backend'] = xpu.info()
        self.log('backend:', xpu.info(), '| CPU processes:', self.procs, '| out_dir:', c.out_dir)
        if xpu.on_gpu():
            self._gpu_vs_cpu()

    def _gpu_vs_cpu(self):
        """Same small synthetic movie through preprocessing, band curves and CONTIN on both backends."""
        c = self.cfg
        q2d, S2d = mv.ipsf_2d_spectrum(48, self.px_m, c.bin_factor, c.wavelength_nm * 1e-9, c.na, c.n_medium,
                                       self.opt['z_list'])
        xpu.set_gpu(False)
        v, _ = mv.synth_movie(TWOPOP, q2d, S2d, 3000, self.dt, np.random.default_rng(0))
        mask = np.zeros((48, 48), bool); mask[6:-6, 6:-6] = True
        out = {}
        for flag in (False, True):
            xpu.set_gpu(flag)
            vv = v.copy(); mv.preprocess_(vv, c.pre_sigma_px)
            cv = mv.band_curves(vv, mask, self.pix_bin_m, list(c.bands[:2]), c.taus[:12], 501, log=lambda *a: None)
            P, _ = ct.invert_kernel_batch(np.array([cv['all']['g']]), self.pipes['all'].kernel(self.D_um)[:12], 1e-3)
            out[flag] = (vv, cv, P)
        xpu.set_gpu(c.use_gpu)
        self.log(f"GPU vs CPU: preprocess max|diff| {np.abs(out[0][0] - out[1][0]).max():.2e}, "
                 f"band curves max|diff| {max(np.abs(out[0][1][n]['g'] - out[1][1][n]['g']).max() for n in out[0][1]):.2e}, "
                 f"CONTIN max|dp| {np.abs(out[0][2] - out[1][2]).max():.2e}   (float32 movie: ~1e-6 expected)")

    # ───────────── A: simulation controls ─────────────
    def controls(self):
        c = self.cfg
        t0 = time.time()
        tab, res = ctl.run_all(c.out_dir, seeds=c.a_seeds, scan_seeds=c.a_scan_seeds, quick=c.quick, log=self.log)
        verdict = ctl.judge_partA(tab)
        self.log(f'\n{"condition":42s} {"like ours":>9s} {"2 peaks":>8s} {"slow":>7s} {"fast":>7s} {"fast share":>10s}')
        for t in tab:
            self.log(f"{t['name']:42s} {t['ours']:>4d}/{t['seeds']:<4d} {t['two_all']:>4d}/{t['seeds']:<3d} "
                     f"{t['slow']:7.3g} {t['fast']:7.3g} {t['fast_share']:10.2f}")
        for k, v in verdict.items():
            self.log(f'  {k:58s} {v}')
        self.A_tab, self.A_res, self.A_verdict = tab, res, verdict
        self.R['A'] = dict(table=tab, verdict=verdict)
        self.save()
        plt = _plt()
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1, 1.4]))
        for n in ['twopop (control)', 'fbm matched', 'confined matched', 'exchange matched']:
            ps = [np.array(r['hp']['runs'][1]['p']) for r in res if r['name'] == n]
            if ps:
                ax[0].semilogx(ctl.D_UM, np.median(ps, 0), label=n)
        for v in REAL_D9.values():
            ax[0].axvline(v, color='k', ls=':', lw=0.8)
        ax[0].set_xlabel('D [um^2/s]'); ax[0].set_ylabel('P(D), median over seeds (lambda=1e-3)')
        ax[0].set_title('A: CONTIN on matched models (dotted = real peaks)'); ax[0].legend(fontsize=8)
        names = [t['name'] for t in tab]; rate = [t['ours'] / max(t['seeds'], 1) for t in tab]
        cols = ['k' if n.startswith('twopop') else 'C0' if n.startswith('fbm') else 'C1' if n.startswith('confined')
                else 'C2' for n in names]
        ax[1].barh(range(len(names)), rate, color=cols); ax[1].set_yticks(range(len(names)))
        ax[1].set_yticklabels(names, fontsize=7); ax[1].invert_yaxis(); ax[1].set_xlabel('"looks like ours" rate')
        ax[1].axvline(0.25, color='r', ls=':')
        ax[1].set_title('A: signature rate (black = two pops, blue fBm, orange confined, green exchange)')
        self.savefig('A_contin_control.png')
        self.log(f'part A {time.time() - t0:.0f}s')

    # ───────────── B0: q test on synthetic movies ─────────────
    def qtest_sim(self):
        c = self.cfg
        t0 = time.time()
        g_all = (1 - c.sim_white) * self.pipes['all'].expected(TWOPOP)
        sim_models = {'twopop': TWOPOP}
        for k in ('fbm', 'confined', 'exchange'):
            f = md.fit_model(k, [self.pipes['all']], [g_all], [np.full(len(c.taus), 2.3e-3)])
            sim_models[k] = f['model']
            self.log(f'matched {k:9s}: {f["text"]}   (rms vs two-pop all-q curve = {f["rms_over_noise"][0]:.2f} x 0.0023)')
        cases = []
        for k, m in sim_models.items():
            for seed in range(c.sim_seeds):
                self.log(f'\n=== synthetic movie: {k} (seed {seed}, {c.sim_n}x{c.sim_n}x{c.n_frames}) : {md.describe(m)}')
                cv, _ = qt.sim_band_case(m, c.sim_n, c.n_frames, self.dt, list(c.bands), c.taus, c.hp_w, self.Q2X,
                                         self.SX, self.opt, seed=seed, white=c.sim_white, pre_sigma_px=c.pre_sigma_px,
                                         n_side=c.n_side, log=self.log)
                r = qt.q_test(cv, [self.pipes[n] for n in self.bnames], self.bnames, log=self.log, procs=self.procs)
                cases.append(dict(model=k, seed=seed, truth=md.describe(m), rows=r['rows'], qs=r['qs'],
                                  verdict=r['verdict'], best=r['cmp']['best'],
                                  dBIC={kk: v['dBIC_vs_twopop'] for kk, v in r['cmp']['fits'].items()}))
                self.log(f'  ({time.time() - t0:.0f}s)')
                gc.collect()
        ov = {k: [cs['verdict']['OVERALL two populations'] for cs in cases if cs['model'] == k] for k in sim_models}
        B0 = 'PASS' if (all(v != 'FAIL' for v in ov['twopop']) and
                        all(v == 'FAIL' for k in ov if k != 'twopop' for v in ov[k])) else 'FAIL'
        self.log(f'\nB0 test validity on synthetic movies: {B0}   {ov}')
        self.B0, self.B0_overall = B0, ov
        self.R['B_sim'] = dict(cases=cases, B0=B0, matched={k: md.describe(m) for k, m in sim_models.items()})
        self.save()
        self._plot_q({f"{cs['model']} s{cs['seed']}": cs['rows'] for cs in cases},
                     'B-1 synthetic movies: two pops must be flat', 'B1_sim_q.png')

    def _plot_q(self, rows_by_label, title, fn):
        plt = _plt()
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
        for lab, rows in rows_by_label.items():
            q2 = np.array([r['q_eff'] ** 2 for r in rows])
            for j, (key, se) in enumerate((('Ds', 'se_log10Ds'), ('Df', 'se_log10Df'))):
                y = np.array([r[key] for r in rows]); e = np.array([r[se] for r in rows])
                ax[j].errorbar(q2, y, yerr=[y - y / 10 ** e, y * 10 ** e - y], marker='o', capsize=3, label=lab)
            ax[2].errorbar(q2, [r['f'] for r in rows], yerr=[r['se_f'] for r in rows], marker='o', capsize=3, label=lab)
        for j, t in enumerate(('slow D per band', 'fast D per band', 'fast fraction per band')):
            ax[j].set_xscale('log'); ax[j].set_xlabel('q_eff^2 [um^-2]'); ax[j].set_title(t)
            if j < 2:
                ax[j].set_yscale('log'); ax[j].set_ylabel('D [um^2/s]  (flat = Gamma ~ q^2)')
        ax[2].legend(fontsize=7); fig.suptitle(title)
        self.savefig(fn)

    # ───────────── data ─────────────
    def load(self):
        from scipy.ndimage import binary_erosion
        from . import data
        c = self.cfg
        t0 = time.time()
        if c.video_path:
            vpath = c.video_path
        else:
            z = data.fetch_zip(c.data_zip, c.cache_zip or None, log=self.log)
            vpath = data.find_video(z, c.extract_dir, log=self.log)
        self.VP = data.load_video(vpath, c.n_frames, c.bin_factor, c.start_frame, log=self.log)
        self.NUC = data.load_mask(c.mask_path, self.VP.shape[1:])
        mv.preprocess_(self.VP, c.pre_sigma_px)
        self.NUC_IN = binary_erosion(self.NUC, iterations=c.erode_px)
        self.log(f'nucleus {int(self.NUC.sum())} px; eroded by {c.erode_px} px for the bands: '
                 f'{int(self.NUC_IN.sum())} px  ({time.time() - t0:.0f}s)')
        plt = _plt()
        plt.figure(figsize=(5, 5)); plt.imshow(self.VP[:200].std(0), cmap='gray')
        plt.contour(self.NUC, [0.5], colors='y'); plt.contour(self.NUC_IN, [0.5], colors='c')
        plt.title('std(200 frames); yellow nucleus, cyan band ROI')
        self.savefig('data_mask.png')

    # ───────────── B: q test on the real movie ─────────────
    def qtest_real(self, curves_npz=None):
        """curves_npz: reuse saved band curves (e.g. reference/T4_2026-12-09/band_curves.npz) instead of the movie."""
        c = self.cfg
        t0 = time.time()
        if curves_npz:
            self.CURV = load_band_curves(curves_npz)
            self.log('band curves from', curves_npz)
        else:
            self.CURV = mv.band_curves(self.VP, self.NUC_IN, self.pix_bin_m, list(c.bands), c.taus, c.hp_w,
                                       n_side=c.n_side, log=self.log)
            np.savez(os.path.join(c.out_dir, 'band_curves.npz'), taus=np.array(c.taus),
                     **{f'{n}_{k}': self.CURV[n][k] for n in self.CURV for k in ('g', 'sig', 'g1', 'g2', 'num', 'den')})
            self.log(f'band curves {time.time() - t0:.0f}s')
        contin_runs, runs_p = {}, {}
        for n, _, _ in c.bands:
            runs = ct.contin_band(self.CURV[n]['g'], self.pipes[n].kernel(self.D_um), self.D_um, c.lambdas)
            runs_p[n] = runs
            contin_runs[n] = [dict(lam=r['lam'], peaks=r['peaks'], mass=r['mass'], slow=r['slow'], fast=r['fast'],
                                   white=r['white'], resid=r['resid']) for r in runs]
            for r in runs:
                self.log(f"  CONTIN {n:>6s} lam={r['lam']:.0e}: peaks {np.round(r['peaks'], 3)} mass "
                         f"{np.round(r['mass'], 2)} white {r['white']:.2f} resid {r['resid']:.5f}")
        if c.plots:
            plt = _plt()
            fig, axs = plt.subplots(1, len(c.bands), figsize=(4 * len(c.bands), 3.3), sharey=True)
            for ax, (n, _, _) in zip(axs, c.bands):
                for r in runs_p[n]:
                    ax.semilogx(self.D_um, r['p'], label=f"lam {r['lam']:.0e}")
                for v in REAL_D9.values():
                    ax.axvline(v, color='k', ls=':', lw=0.8)
                ax.set_title(f"{n}  q_eff={math.sqrt(self.pipes[n].q2_eff_um):.1f}/um"); ax.set_xlabel('D [um^2/s]')
            axs[0].set_ylabel('P(D)'); axs[0].legend(fontsize=7)
            self.savefig('B2_real_contin_bands.png')

        B = qt.q_test(self.CURV, [self.pipes[n] for n in self.bnames], self.bnames, log=self.log, procs=self.procs)
        self.B = B
        self.R['B_real'] = dict(rows=B['rows'], qs=B['qs'], verdict=B['verdict'], contin=contin_runs,
                                fits={k: dict(text=v['text'], chi2=v['chi2'], dBIC=v['dBIC_vs_twopop'], theta=v['theta'],
                                              rms_over_noise=v['rms_over_noise'])
                                      for k, v in B['cmp']['fits'].items()},
                                inflation=B['cmp']['inflation'],
                                noise={n: dict(sig_median=float(np.median(self.CURV[n]['sig'])),
                                               half=self.CURV[n]['half_noise']) for n in self.CURV})
        # extended joint fits: is there a two-population variant whose rates do not scale as q^2?
        self.log('extended joint fits (base models + two pops with q-independent rates / Gamma ~ q^nu):')
        ext = md.compare_models([self.pipes[n] for n in self.bnames], [self.CURV[n]['g'] for n in self.bnames],
                                [self.CURV[n]['sig'] for n in self.bnames], kinds=md.FIT_MODELS + md.EXT_MODELS,
                                procs=self.procs)
        self.R['B_ext'] = {k: dict(text=v['text'], dBIC=v['dBIC_vs_twopop'], chi2=v['chi2'], rms=v['rms_over_noise'])
                           for k, v in ext['fits'].items()}
        json.dump(self.R['B_ext'], open(os.path.join(c.out_dir, 'ext_fits.json'), 'w'), indent=1)
        self.save()
        if not c.plots:
            return
        plt = _plt()
        self._plot_q({'real': B['rows']}, 'B-2 real movie (flat = two populations)', 'B2_real_q.png')
        fig, axs = plt.subplots(1, len(self.bnames), figsize=(4.2 * len(self.bnames), 3.4), sharey=True)
        for j, (ax, n) in enumerate(zip(axs, self.bnames)):
            ax.errorbar(c.taus, self.CURV[n]['g'], yerr=self.CURV[n]['sig'], fmt='ko', ms=3, capsize=2, label='data')
            for k, f in B['cmp']['fits'].items():
                ax.plot(c.taus, f['curves'][j], label=f"{k} (dBIC {f['dBIC_vs_twopop']:+.0f})")
            ax.set_xscale('log'); ax.set_title(n); ax.set_xlabel('tau [frames]')
        axs[0].set_ylabel('G(tau)'); axs[0].legend(fontsize=7)
        self.savefig('B2_real_joint_fits.png')

    # ───────────── C / D9: whole-nucleus P(D) + model comparison ─────────────
    def whole_pd(self):
        c = self.cfg
        t0 = time.time()
        CW = mv.band_curves(self.VP, self.NUC, self.pix_bin_m, [('all', None, None)], c.taus, c.hp_w,
                            n_side=c.n_side, log=self.log)['all']
        idx = [c.taus.index(t) for t in c.recon_taus]
        pipe_r = md.Pipe(c.recon_taus, self.T_eff, self.dt, self.bspec[0][1], self.bspec[0][2], hp_W=c.hp_w)
        out = {}
        for tag, pipe, g, sig in (('RECON_TAUS (D9 lags)', pipe_r, CW['g'][idx], CW['sig'][idx]),
                                  ('TAUS (to 1024)', self.pipes['all'], CW['g'], CW['sig'])):
            self.log(f'\n--- whole nucleus ({CW["n_px"]} px), {tag}: half-split noise {CW["half_noise"]:.5f} ---')
            runs = ct.contin_band(g, pipe.kernel(self.D_um), self.D_um, c.lambdas, win=(0.09, 100.0))
            sigC = ct.contin_signature([dict(peaks=r['peaks'], peak_mass=r['mass'], p=r['p'], resid=r['resid'])
                                        for r in runs], self.D_um)
            for r in runs:
                self.log(f"  CONTIN lam={r['lam']:.0e}: peaks {np.round(r['peaks'], 3)} mass {np.round(r['mass'], 2)} "
                         f"white {r['white']:.2f}")
            self.log(f'  two-peak signature: {sigC["ours"]}  (slow {sigC["slow"]:.3g}, fast {sigC["fast"]:.3g}, '
                     f'fast share {sigC["fast_share"]:.2f})')
            cmp_ = md.compare_models([pipe], [g], [sig], verbose=True, procs=self.procs)
            d = {k: v['dBIC_vs_twopop'] for k, v in cmp_['fits'].items() if k != 'twopop'}
            v = 'FAIL' if any(x < -10 for x in d.values()) else 'PASS' if all(x > 10 for x in d.values()) else 'INCONCLUSIVE'
            self.log(f'  C verdict ({tag}): {v}')
            out[tag] = dict(verdict=v, inflation=cmp_['inflation'], signature=sigC,
                            contin=[dict(lam=r['lam'], peaks=r['peaks'], mass=r['mass'], white=r['white'], p=r['p'])
                                    for r in runs],
                            fits={k: dict(text=f['text'], chi2=f['chi2'], dBIC=f['dBIC_vs_twopop'],
                                          rms_over_noise=f['rms_over_noise'][0], curve=f['curves'][0])
                                  for k, f in cmp_['fits'].items()},
                            g=g, sig=sig, taus=list(c.recon_taus if tag.startswith('RECON') else c.taus))
        self.C = out
        self.R['C'] = out
        self.save()
        plt = _plt()
        fig, ax = plt.subplots(2, 2, figsize=(12, 7.6))
        for j, (tag, o) in enumerate(out.items()):
            for r in o['contin']:
                ax[0, j].semilogx(self.D_um, r['p'], label=f"lam {r['lam']:.0e}")
            ax[0, j].set_title(f'whole-nucleus P(D), {tag}'); ax[0, j].set_xlabel('D [um^2/s]'); ax[0, j].legend(fontsize=7)
            ax[1, j].errorbar(o['taus'], o['g'], yerr=o['sig'], fmt='ko', ms=3, capsize=2, label='data')
            for k, f in o['fits'].items():
                ax[1, j].plot(o['taus'], f['curve'], label=f"{k} dBIC {f['dBIC']:+.0f}")
            ax[1, j].set_xscale('log'); ax[1, j].set_xlabel('tau [frames]'); ax[1, j].legend(fontsize=7)
        self.savefig('C_whole_nucleus.png')
        self.log(f'part C {time.time() - t0:.0f}s')

    # ───────────── D11: Wiener bands + movies ─────────────
    def wiener(self):
        c = self.cfg
        t0 = time.time()
        tw = self.B['cmp']['fits']['twopop']['model']
        Ds, Df, ff = tw['Ds'], tw['Df'], tw['f']
        fit_all = md.fit_model('twopop', [self.pipes['all']], [self.CURV['all']['g']], [self.CURV['all']['sig']])
        white = float(1 - fit_all['A'][0])
        P = self.pipes['all']
        self.log(f'populations (joint 4-band fit): D_slow {Ds:.3g}, D_fast {Df:.3g} um^2/s, f_fast {ff:.2f}; '
                 f'white {white:.2f}; tau ~ {wn.tau_frames(Ds, P.q2_eff_um, self.dt):.0f} / '
                 f'{wn.tau_frames(Df, P.q2_eff_um, self.dt):.0f} frames')
        filt = wn.wiener_filters(Ds, Df, ff, white, P.q2_um, P.S, self.dt, self.VP.shape[0], c.hp_w)
        self.log(f"Wiener band purity (expected): slow {filt['purity_slow']:.0%}, fast {filt['purity_fast']:.0%}")
        plt = _plt()
        fq = filt['freq']
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
        for k, l_ in (('S_slow', 'slow pop.'), ('S_fast', 'fast pop.'), ('S_white', 'white')):
            ax[0].loglog(fq[1:], filt[k][1:], label=l_)
        ax[0].set_xlabel('Hz'); ax[0].legend(fontsize=7); ax[0].set_title('spectra from the fit', fontsize=9)
        ax[1].semilogx(fq[1:], filt['H_slow'][1:], label='H_slow'); ax[1].semilogx(fq[1:], filt['H_fast'][1:], label='H_fast')
        ax[1].set_xlabel('Hz'); ax[1].legend(fontsize=7)
        ax[1].set_title(f"Wiener filters (purity slow {filt['purity_slow']:.0%}, fast {filt['purity_fast']:.0%})", fontsize=9)
        self.savefig('twostage_wiener_filters.png')
        wp = wn.wiener_pass(self.VP, filt, c.hp_w, sub=c.vid_sub, step=c.vid_step)
        self.log(f'Wiener pass done ({time.time() - t0:.0f}s, {xpu.info()})')
        mp = wn.maps(wp, filt, self.NUC)
        mp['Minv'] = filt['Minv']
        self.log(f"fast-population fraction map: median {np.nanmedian(mp['share']):.2f}; half1 vs half2 "
                 f"r = {mp['r_half']:.2f} (>0.5 = pattern is real)")
        fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
        for a_, d_, tl in ((ax[0], mp['fast_rms'], 'fast band RMS'), (ax[1], mp['slow_rms'], 'slow band RMS'),
                           (ax[2], mp['share'], 'fast-population fraction'),
                           (ax[3], mp['share_half_diff'], f"share half1 - half2 (r = {mp['r_half']:.2f})")):
            im_ = a_.imshow(d_, cmap='viridis'); plt.colorbar(im_, ax=a_, fraction=0.046)
            a_.set_title(tl, fontsize=9); a_.axis('off')
        self.savefig('twostage_movie_maps.png')
        files = []
        if c.make_movies:
            files = wn.make_movies(wp, mp, self.NUC, self.NUC_IN, c.out_dir, self.dt, Ds, list(c.bands),
                                   self.B['rows'], self.pix_bin_m, win=c.vid_win, fps=c.vid_fps, log=self.log)
        self.R['movies'] = dict(D_slow=Ds, D_fast=Df, f_fast=ff, white=white, purity_slow=filt['purity_slow'],
                                purity_fast=filt['purity_fast'], share_median=float(np.nanmedian(mp['share'])),
                                r_half=mp['r_half'], files=[os.path.basename(p) for p in files])
        self.save()
        del wp
        gc.collect()

    # ───────────── DDM ─────────────
    def ddm(self):
        c = self.cfg
        t0 = time.time()
        mdat = ddm_.mode_acfs(self.VP, self.NUC, self.pix_bin_m, c.taus, c.hp_w, log=self.log)
        self.log(f"mode ACFs: {len(mdat['q'])} modes, T_eff {mdat['Teff']}  ({time.time() - t0:.0f}s, {xpu.info()})")
        spec = ddm_.spectrum_check(mdat, self.Q2X, self.SX, c.pre_sigma_px, self.pix_bin_m, list(c.bands), self.pipes,
                                   log=self.log)
        rings, rpipes, rnames, rows = ddm_.ring_fits(mdat, c.taus, self.dt, c.hp_w, log=self.log, procs=self.procs)
        gq = ddm_.gamma_q(rows, c.taus, self.dt, log=self.log)
        plt = _plt()
        fig, ax = plt.subplots(1, 1, figsize=(6.5, 4))
        ax.semilogy(spec['qc'], spec['P_meas'], 'k.', ms=3, label='measured power per mode')
        ax.axhline(spec['floor'], color='gray', ls=':', label='white floor (q > 18)')
        ax.semilogy(spec['qc'], spec['P_signal'], 'C0-', label='measured - floor')
        ax.semilogy(spec['qc'], spec['P_model'], 'C1--', label='scalar iPSF x preprocessing (scaled)')
        ax.set_xlabel('|q| [rad/um]'); ax.set_ylabel('power'); ax.set_xlim(0, 25); ax.legend(fontsize=7)
        ax.set_title('spatial spectrum: data vs kernel model', fontsize=9)
        self.savefig('ddm_spectrum_check.png')
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
        for lab, col in (('slow', 'C0'), ('fast', 'C3')):
            g = gq[lab]; q, G, se, ok = g['q'], g['Gamma'], g['se'], g['ok']
            ax[0].errorbar(q[ok], G[ok], yerr=[G[ok] - G[ok] / 10 ** se[ok], G[ok] * 10 ** se[ok] - G[ok]], fmt='o',
                           color=col, capsize=2, label=f"{lab}: nu = {g['nu']:.2f} ± {g['se_nu']:.2f}")
            ax[0].plot(q[~ok], G[~ok], 'x', color=col, alpha=0.4)
            qq = np.linspace(q.min(), q.max(), 50)
            ax[0].plot(qq, g['D'] * qq ** 2 + g['k'], '-', color=col, lw=0.8)
        qq = np.linspace(*ddm_.Q_RANGE, 20)
        G9 = gq['fast']['D'] * 81 + gq['fast']['k'] if np.isfinite(gq['fast']['D']) else 300
        for p_, ls in ((2, ':'), (1, '--')):
            ax[0].plot(qq, G9 * (qq / 9) ** p_, 'k' + ls, lw=0.7, label=f'slope {p_}')
        ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('|q| [rad/um]'); ax[0].set_ylabel('Gamma [1/s]')
        ax[0].legend(fontsize=7); ax[0].set_title('DDM: decay rate per ring (x = outside the lag window)', fontsize=9)
        ax[1].errorbar(gq['slow']['q'], [r['f'] for r in rows], yerr=[r['se_f'] for r in rows], fmt='o', color='k',
                       capsize=2)
        ax[1].set_xlabel('|q| [rad/um]'); ax[1].set_ylabel('fast fraction f'); ax[1].set_title('fast fraction per ring', fontsize=9)
        self.savefig('ddm_gamma_q.png')
        n_ = len(rnames); nc = min(6, n_); nr = int(math.ceil(n_ / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(3 * nc, 2.6 * nr), sharey=True)
        for j, (nm, p_) in enumerate(zip(rnames, rpipes)):
            a_ = np.ravel(axs)[j]; r_ = rows[j]
            a_.errorbar(c.taus, rings[nm]['g'], yerr=rings[nm]['sig'], fmt='k.', ms=3)
            a_.plot(c.taus, r_['A'] * p_.expected(dict(kind='twopop', Ds=r_['Ds'], Df=r_['Df'], f=r_['f'])), 'r-', lw=0.8)
            a_.set_xscale('log'); a_.set_title(f"{nm}: rms/noise {r_['rms_over_noise']:.1f}", fontsize=7)
        self.savefig('ddm_ring_fits.png')
        D = dict(crop=mdat['crop'], spectrum=spec['rows'], rows=rows, white_floor=spec['floor'],
                 **{lab: {k: v for k, v in gq[lab].items() if k not in ('q', 'Gamma', 'se', 'ok')} for lab in gq})
        self.DDM = D
        self.R['DDM'] = D
        self.save()
        json.dump(D, open(os.path.join(c.out_dir, 'ddm_results.json'), 'w'), indent=1, default=_json_default)
        self.log(f'DDM {time.time() - t0:.0f}s')

    # ───────────── summary ─────────────
    def summary(self, zip_out=True):
        md_ = summary_markdown(self.R)
        open(os.path.join(self.cfg.out_dir, 'summary.md'), 'w').write(md_)
        self.log(md_)
        if zip_out:
            zp = shutil.make_archive(os.path.abspath(self.cfg.out_dir.rstrip('/')), 'zip', self.cfg.out_dir)
            self.log('zipped:', zp)
            return zp
        return md_

    def run_all(self, steps=('controls', 'qtest_sim', 'load', 'qtest_real', 'whole_pd', 'wiener', 'ddm')):
        self.setup()
        for s in steps:
            self.log(f'\n######## {s} ########')
            getattr(self, s)()
        return self.summary()


# ───────────────────────────── shared helpers ─────────────────────────────
def load_band_curves(path):
    """band_curves.npz -> {band: dict(g, sig, g1, g2, num, den, half_noise)} (as movie.band_curves)."""
    d = np.load(path)
    names = sorted({k.rsplit('_', 1)[0] for k in d.files if k != 'taus'})
    out = {}
    for n in names:
        cv = {k: d[f'{n}_{k}'] for k in ('g', 'sig', 'g1', 'g2', 'num', 'den')}
        cv['half_noise'] = float(np.sqrt(((cv['g1'] - cv['g2']) ** 2).mean()) / 2)
        out[n] = cv
    return out


def summary_markdown(R):
    """The summary table (tests A0-A3, B0, Q1-Q4, C, DDM, Wiener) from a results dict."""
    rows = []
    if 'A' in R:
        tab, v = R['A']['table'], R['A']['verdict']
        tw = next(t for t in tab if t['name'].startswith('twopop'))
        rows.append(('A0', 'positive control reproduces the two-peak signature', f"{tw['ours']}/{tw['seeds']}",
                     v['positive control (two pops) reproduces the signature']))
        for code, fam in (('A1', 'fbm'), ('A2', 'confined'), ('A3', 'exchange')):
            tm = next(t for t in tab if t['name'] == f'{fam} matched')
            sc_ = [t for t in tab if t['scan'] and t['name'].startswith(fam)]
            mx = max([t['ours'] / max(t['seeds'], 1) for t in sc_] or [0])
            rows.append((code, f'{fam}: cannot mimic the two-peak CONTIN signature',
                         f"matched {tm['ours']}/{tm['seeds']}, scan max {mx:.0%}",
                         v[f'{fam}: cannot mimic the two-peak signature']))
    if 'B_sim' in R:
        ov = {}
        for cs in R['B_sim']['cases']:
            ov.setdefault(cs['model'], []).append(cs['verdict']['OVERALL two populations'])
        rows.append(('B0', 'q test separates the models on synthetic movies',
                     '; '.join(f"{k}: {'/'.join(v)}" for k, v in ov.items()), R['B_sim']['B0']))
    if 'B_real' in R:
        qs, vB, fits = R['B_real']['qs'], R['B_real']['verdict'], R['B_real']['fits']
        rows.append(('Q1', 'slow rate ~ q^2', f"nu_slow = {qs['nu_slow']:.2f} ± {qs['se_nu_slow']:.2f}",
                     vB['Q1 slow rate ~ q^2']))
        rows.append(('Q2', 'fast rate ~ q^2', f"nu_fast = {qs['nu_fast']:.2f} ± {qs['se_nu_fast']:.2f}",
                     vB['Q2 fast rate ~ q^2']))
        rows.append(('Q3', 'f_fast independent of q', f"{qs['f_slope_per_dec_q2']:+.3f} ± {qs['se_f_slope']:.3f} /dec q^2",
                     vB['Q3 f_fast independent of q']))
        rows.append(('Q4', 'joint 4-band fit: alternatives dBIC > +10',
                     ', '.join(f"{k} {v['dBIC']:+.0f}" for k, v in fits.items() if k != 'twopop'),
                     vB['Q4 joint multi-band fit']))
        rows.append(('Q', 'OVERALL two populations (q test, real movie)', '', vB['OVERALL two populations']))
    for tag, o in R.get('C', {}).items():
        rows.append(('C', f'whole nucleus model comparison, {tag}',
                     ', '.join(f"{k} {v['dBIC']:+.0f}" for k, v in o['fits'].items() if k != 'twopop'), o['verdict']))
    md_ = ['| | test | measured | result |', '|---|---|---|---|'] + [f'| {a} | {b} | {c} | **{d}** |' for a, b, c, d in rows]
    if 'B_real' in R:
        md_ += ['', '**Real-movie per-band two-population fits**', '',
                '| band | q_eff [1/um] | D_slow [um^2/s] | D_fast [um^2/s] | f_fast | rms/noise |', '|---|---|---|---|---|---|']
        md_ += [f"| {r['band']} | {r['q_eff']:.2f} | {r['Ds']:.3g} (±{r['se_log10Ds']:.2f} dec) | {r['Df']:.3g} "
                f"(±{r['se_log10Df']:.2f} dec) | {r['f']:.2f} ± {r['se_f']:.2f} | {r['rms_over_noise']:.2f} |"
                for r in R['B_real']['rows']]
        fits = R['B_real']['fits']
        md_ += ['', '**Joint 4-band fits (real movie)**', '',
                '| model | dBIC vs two pops | rms/noise per band | parameters |', '|---|---|---|---|']
        md_ += [f"| {k} | {v['dBIC']:+.1f} | {', '.join(f'{x:.2f}' for x in v['rms_over_noise'])} | {v['text']} |"
                for k, v in sorted(fits.items(), key=lambda kv: kv[1]['dBIC'])]
    if 'B_ext' in R:
        md_ += ['', '**Extended joint 4-band fits**', '', '| model | dBIC vs two pops | parameters |', '|---|---|---|']
        md_ += [f"| {k} | {v['dBIC']:+.1f} | {v['text']} |" for k, v in sorted(R['B_ext'].items(), key=lambda kv: kv[1]['dBIC'])]
    if 'DDM' in R:
        D = R['DDM']
        md_ += ['', '**DDM (no iPSF kernel)**', '',
                '| population | nu (Gamma ~ q^nu) | D [um^2/s] (Gamma = D q^2 + k) | k [1/s] | q-indep. share at q=9 | reading |',
                '|---|---|---|---|---|---|']
        md_ += [f"| {lab} | {D[lab]['nu']:.2f} ± {D[lab]['se_nu']:.2f} | {D[lab]['D']:.3g} ± {D[lab]['se_D']:.2g} | "
                f"{D[lab]['k']:.3g} ± {D[lab]['se_k']:.2g} | {D[lab]['k_share_at_q9']:.0%} | {D[lab]['verdict']} |"
                for lab in ('slow', 'fast')]
    if 'movies' in R:
        m = R['movies']
        md_ += ['', f"**Wiener bands**: D_slow {m['D_slow']:.3g}, D_fast {m['D_fast']:.3g} um^2/s, f_fast {m['f_fast']:.2f}, "
                f"white {m['white']:.2f}; purity slow {m['purity_slow']:.0%}, fast {m['purity_fast']:.0%}; "
                f"fast-fraction median {m['share_median']:.2f}, half-split r {m['r_half']:.2f}"]
    if 'B_real' in R:
        md_ += ['', f"noise inflation applied before dBIC: {R['B_real']['inflation']:.2f} (B)"
                + ''.join(f", {t}: {o['inflation']:.2f}" for t, o in R.get('C', {}).items())]
    return '\n'.join(md_)
