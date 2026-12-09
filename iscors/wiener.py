"""Wiener separation of the movie into the slow- and fast-population bands (D11, new version) and the
movies made from it.

Populations = the joint 4-band two-population fit (D_s, D_f, f_fast); white share = 1 - A of the all-q
curve; the temporal power spectrum of each population is the all-q iPSF kernel ACF (preprocessing
high-pass included), so

    H_slow = S_slow / (S_slow + S_fast + S_white),   H_fast = S_fast / (...)

come from the fit, not from a hand-picked band. The drift high-pass (same HP_W boxcar) is applied first
and included in the 3x3 band-power unmixing that turns (fast, slow, white) band powers into a
fast-population fraction per pixel.
"""
import math
import os

import numpy as np

from . import xpu
from .models import isf


def wiener_filters(D_slow, D_fast, f_fast, white, q2_um, S, dt, T, hp_W):
    """Spectra, Wiener filters, expected purities and the band-power unmixing matrix."""
    nfft = 1 << int(np.ceil(np.log2(2 * T)))
    kk = np.arange(nfft // 2 + 1, dtype=float)

    def _spec(D):
        c = isf(q2_um, kk * dt, dict(kind='brown', D=D)) @ S
        c = c / c[0]
        return np.maximum(np.fft.rfft(np.r_[c, c[-2:0:-1]]).real, 0.0)
    A_ = 1 - white
    S_s = A_ * (1 - f_fast) * _spec(D_slow); S_f = A_ * f_fast * _spec(D_fast)
    S_n = np.full_like(S_s, white)
    den = S_s + S_f + S_n + 1e-30
    H_s, H_f, H_n = S_s / den, S_f / den, S_n / den
    wts = np.full(len(kk), 2.0); wts[0] = wts[-1] = 1.0; wts /= nfft
    units = [S_f / max((wts * S_f).sum(), 1e-30), S_s / max((wts * S_s).sum(), 1e-30), np.ones_like(S_n)]
    fc = kk / nfft
    with np.errstate(invalid='ignore', divide='ignore'):
        Bx = np.where(fc > 0, np.sin(np.pi * fc * hp_W) / (hp_W * np.sin(np.pi * fc)), 1.0)
    hpT = (1.0 - Bx) ** 2
    Mmix = np.array([[(wts * Hi ** 2 * Uj * hpT).sum() for Uj in units] for Hi in (H_f, H_s, H_n)])
    pur_s = float((H_s ** 2 * S_s).sum() / (H_s ** 2 * den).sum())
    pur_f = float((H_f ** 2 * S_f).sum() / (H_f ** 2 * den).sum())
    return dict(nfft=nfft, freq=np.fft.rfftfreq(nfft, d=dt), S_slow=S_s, S_fast=S_f, S_white=S_n,
                H_slow=H_s, H_fast=H_f, H_white=H_n, Minv=np.linalg.inv(Mmix), purity_slow=pur_s, purity_fast=pur_f)


def wiener_pass(v, filt, hp_W, sub=10, step=50, row_chunk=8):
    """One pass over the movie in row chunks (GPU if on): drift high-pass -> Wiener bands.

    Returns dict: t_ok (frames kept after trimming), t_sub (movie frames), slow_frames / hp_frames
    (every `sub`-th kept frame), Pf / Ps / Pn (band powers in blocks of `step` frames) and the
    per-half mean powers (for the half-split check)."""
    X = xpu.xp()
    T, H, W = v.shape
    nfft = filt['nfft']
    m = hp_W // 2
    t_ok = np.arange(m, T - m)
    nb = len(t_ok) // step
    hh = len(t_ok) // 2
    t_sub = t_ok[::sub]
    slow_frames = np.zeros((len(t_sub), H, W), np.float32)
    hp_frames = np.zeros((len(t_sub), H, W), np.float32)
    Pf = np.zeros((nb, H, W), np.float32); Ps = np.zeros_like(Pf); Pn = np.zeros_like(Pf)
    Ph = {k: np.zeros((H, W)) for k in ('f1', 's1', 'n1', 'f2', 's2', 'n2')}
    Hs_x, Hf_x, Hn_x = (xpu.asxp(filt[k])[:, None, None] for k in ('H_slow', 'H_fast', 'H_white'))
    lo_x = xpu.asxp(np.clip(np.arange(T) - m, 0, T)); hi_x = xpu.asxp(np.clip(np.arange(T) + m + 1, 0, T))
    cnt_x = (hi_x - lo_x).astype(np.float64)[:, None, None]
    tok_x, tsub_x = xpu.asxp(t_ok), xpu.asxp(t_sub)

    def _blkpow(a):
        return xpu.asnp((a[:nb * step] ** 2).reshape(nb, step, *a.shape[1:]).mean(1))
    for r in range(0, H, row_chunk):
        blk = xpu.asxp(v[:, r:r + row_chunk], dtype=np.float64)
        cs = X.concatenate([X.zeros((1,) + blk.shape[1:]), X.cumsum(blk, 0)], 0)
        blk = blk - (cs[hi_x] - cs[lo_x]) / cnt_x                      # = movie.highpass_video_
        del cs
        hp_frames[:, r:r + row_chunk] = xpu.asnp(blk[tsub_x])
        blk = blk - blk.mean(0, keepdims=True)
        F_ = X.fft.rfft(blk, n=nfft, axis=0)
        fast = X.fft.irfft(F_ * Hf_x, n=nfft, axis=0)[:T][tok_x]
        slow = X.fft.irfft(F_ * Hs_x, n=nfft, axis=0)[:T][tok_x]
        nse = X.fft.irfft(F_ * Hn_x, n=nfft, axis=0)[:T][tok_x]
        del F_, blk
        slow_frames[:, r:r + row_chunk] = xpu.asnp(slow[::sub])
        Pf[:, r:r + row_chunk] = _blkpow(fast); Ps[:, r:r + row_chunk] = _blkpow(slow); Pn[:, r:r + row_chunk] = _blkpow(nse)
        for k, sl in (('1', slice(0, hh)), ('2', slice(hh, None))):
            Ph['f' + k][r:r + row_chunk] = xpu.asnp((fast[sl] ** 2).mean(0))
            Ph['s' + k][r:r + row_chunk] = xpu.asnp((slow[sl] ** 2).mean(0))
            Ph['n' + k][r:r + row_chunk] = xpu.asnp((nse[sl] ** 2).mean(0))
        del fast, slow, nse
    xpu.free_mem()
    return dict(t_ok=t_ok, t_sub=t_sub, slow_frames=slow_frames, hp_frames=hp_frames, Pf=Pf, Ps=Ps, Pn=Pn, Ph=Ph,
                step=step)


def share_map(pf, ps, pn, Minv, nuc):
    """Fast-population fraction per pixel from (fast, slow, white) band powers (sigma = 2 px smoothing
    inside the nucleus)."""
    from scipy.ndimage import gaussian_filter
    w = gaussian_filter(nuc.astype(float), 2)
    sm2 = lambda a: gaussian_filter(np.where(nuc, a, 0.0), 2) / np.maximum(w, 1e-6)  # noqa: E731
    P_ = np.stack([sm2(pf), sm2(ps), sm2(pn)], 0).reshape(3, -1)
    a_ = (Minv @ P_).reshape(3, *pf.shape)
    af, as_ = np.clip(a_[0], 0, None), np.clip(a_[1], 0, None)
    return np.where(nuc, af / np.maximum(af + as_, 1e-30), np.nan)


def maps(wp, filt, nuc):
    """Fast / slow RMS, fast-fraction map and the half-split reproducibility r."""
    from scipy.ndimage import gaussian_filter
    w = gaussian_filter(nuc.astype(float), 2)
    sm2 = lambda a: gaussian_filter(np.where(nuc, a, 0.0), 2) / np.maximum(w, 1e-6)  # noqa: E731
    Minv, Ph = filt['Minv'], wp['Ph']
    sh = share_map(wp['Pf'].mean(0), wp['Ps'].mean(0), wp['Pn'].mean(0), Minv, nuc)
    sh1 = share_map(Ph['f1'], Ph['s1'], Ph['n1'], Minv, nuc)
    sh2 = share_map(Ph['f2'], Ph['s2'], Ph['n2'], Minv, nuc)
    ok = np.isfinite(sh1) & np.isfinite(sh2)
    r_half = float(np.corrcoef(sh1[ok], sh2[ok])[0, 1])
    rms = lambda P: np.where(nuc, np.sqrt(np.clip(sm2(P.mean(0)), 0, None)), np.nan)  # noqa: E731
    return dict(fast_rms=rms(wp['Pf']), slow_rms=rms(wp['Ps']), share=sh, share_half_diff=sh1 - sh2, r_half=r_half)


# ───────────────────────────── movies ─────────────────────────────
def save_movie(fig, update, n, path_noext, fps, gif_every=2, log=print):
    """mp4 (ffmpeg) + gif (pillow, every `gif_every`-th frame). Returns the written paths."""
    import matplotlib.animation as animation
    import matplotlib.pyplot as plt
    out = []
    ani = animation.FuncAnimation(fig, update, frames=n, interval=1000 / fps, blit=False)
    try:
        ani.save(path_noext + '.mp4', writer=animation.FFMpegWriter(fps=fps, bitrate=2400)); out.append(path_noext + '.mp4')
    except Exception as e:                                           # noqa: BLE001
        log('mp4 failed:', e)
    ani_g = animation.FuncAnimation(fig, update, frames=range(0, n, gif_every), interval=1000 * gif_every / fps,
                                    blit=False)
    try:
        ani_g.save(path_noext + '.gif', writer=animation.PillowWriter(fps=max(1, fps // gif_every)))
        out.append(path_noext + '.gif')
    except Exception as e:                                           # noqa: BLE001
        log('gif failed:', e)
    plt.close(fig)
    log('[movie]', ', '.join(out))
    return out


def make_movies(wp, mp, nuc, nuc_in, out_dir, dt, D_slow, bands, band_rows, pixel_m, win=500, fps=20,
                gif_every=2, log=print):
    """twostage_slow_band, twostage_fast_share (sliding window `win` frames) and twostage_q_bands."""
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    from .movie import bandpass_movie
    sm1 = lambda a: np.where(nuc, gaussian_filter(a, 1), np.nan)  # noqa: E731
    t_sub, t_ok, step = wp['t_sub'], wp['t_ok'], wp['step']
    files = []
    # 1: slow band
    sf = wp['slow_frames']
    vmax = float(np.nanpercentile(np.abs(sf[:, nuc]), 99))
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    im1 = ax.imshow(sm1(sf[0]), cmap='viridis', vmin=-vmax, vmax=vmax); ax.axis('off')
    plt.colorbar(im1, ax=ax, fraction=0.046, label='slow band (contrast)')
    tt1 = ax.set_title('', fontsize=9)

    def _u1(i):
        im1.set_data(sm1(sf[i]))
        tt1.set_text(f'slow population (D ~ {D_slow:.2g} um^2/s)  t = {t_sub[i] * dt:.2f} s'); return im1, tt1
    files += save_movie(fig, _u1, len(sf), os.path.join(out_dir, 'twostage_slow_band'), fps, gif_every, log)
    # 2: sliding-window fast share
    nw = win // step
    nb = wp['Pf'].shape[0]
    frames2 = [share_map(wp['Pf'][i:i + nw].mean(0), wp['Ps'][i:i + nw].mean(0), wp['Pn'][i:i + nw].mean(0),
                         mp['Minv'], nuc) for i in range(0, nb - nw + 1)]
    lo2, hi2 = np.nanpercentile(mp['share'], 2), np.nanpercentile(mp['share'], 98)
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    im2 = ax.imshow(frames2[0], cmap='viridis', vmin=lo2, vmax=hi2); ax.axis('off')
    plt.colorbar(im2, ax=ax, fraction=0.046, label='fast-population fraction')
    tt2 = ax.set_title('', fontsize=9)

    def _u2(i):
        im2.set_data(frames2[i]); s0 = t_ok[i * step] * dt
        tt2.set_text(f'fast fraction, window {s0:.2f}-{s0 + win * dt:.2f} s'); return im2, tt2
    files += save_movie(fig, _u2, len(frames2), os.path.join(out_dir, 'twostage_fast_share'), max(5, fps // 2),
                        gif_every, log)
    # 3: q bands of the drift-free frames
    qb = {n: bandpass_movie(wp['hp_frames'], pixel_m, c, w) for n, c, w in bands if c is not None}
    fig, axs = plt.subplots(1, len(qb), figsize=(4.2 * len(qb), 4.4))
    ims = []
    for a_, (n, mv) in zip(axs, qb.items()):
        lim = float(np.nanpercentile(np.abs(mv[:, nuc_in]), 99))
        ims.append(a_.imshow(np.where(nuc_in, mv[0], np.nan), cmap='viridis', vmin=-lim, vmax=lim))
        rw = next(r for r in band_rows if r['band'] == n)
        a_.set_title(f"{n}: q_eff {rw['q_eff']:.1f}/um\nD_s {rw['Ds']:.2g}, D_f {rw['Df']:.2g}, f {rw['f']:.2f}",
                     fontsize=8)
        a_.axis('off')
    tt3 = fig.suptitle('', fontsize=10)

    def _u3(i):
        for im_, mv in zip(ims, qb.values()):
            im_.set_data(np.where(nuc_in, mv[i], np.nan))
        tt3.set_text(f'drift-free signal per q band   t = {t_sub[i] * dt:.2f} s'); return ims
    files += save_movie(fig, _u3, len(t_sub), os.path.join(out_dir, 'twostage_q_bands'), fps, gif_every, log)
    return files


def tau_frames(D, q2_eff_um, dt):
    return 1.0 / (D * q2_eff_um * dt) if D > 0 else math.inf
