# ===== 補丁：用這次 GPU run 的結果做影片（貼在 iscors_twostage_q_test.ipynb 最後，跑完全部之後執行） =====
# Uses what is already in memory: VP (preprocessed movie), NUC, B_REAL (joint 4-band two-population fit),
# CURV, PIPES, BANDS, HP_W, DT, PIX_BIN_M, OUT_DIR. Nothing is downloaded or reloaded.
#
# Same construction as D11 (patch_d11_movie.py), with the populations of THIS run:
#   slow / fast populations = the joint 4-band two-population fit (D_s, D_f, f_fast);
#   white share = 1 - A of the all-q curve; ACF of each population = the all-q iPSF kernel column
#   (preprocessing high-pass included), so the Wiener filters
#       H_slow = S_slow / (S_slow + S_fast + S_white),  H_fast = S_fast / (...)
#   come from the fit, not from a hand-picked band.  Drift is removed first (same HP_W boxcar).
# Movies (viridis, sequential), each as .mp4 and .gif:
#   twostage_slow_band      slow-population band, every VID_SUB frames
#   twostage_fast_share     sliding-window fast-population fraction (3x3 band-power unmixing, as D11)
#   twostage_q_bands        the 4 spatial-frequency bands side by side (drift-free signal, every VID_SUB frames)
# plus twostage_movie_maps.png (fast RMS, slow RMS, fast share, half1 - half2) and a fresh output zip.
import matplotlib.animation as animation
from scipy.ndimage import gaussian_filter as _gf

VID_SUB  = 10        # movie frame = every VID_SUB-th camera frame
VID_WIN  = 500       # sliding window of the share movie (frames)
VID_STEP = 50        # share movie step (frames)
VID_FPS  = 20
GIF_EVERY = 2        # gif keeps every 2nd movie frame (smaller file)
ROW_CHUNK = 8        # image rows per GPU/CPU chunk

t0 = time.time()
X_ = xpu.xp()
T_, H_, W_ = VP.shape
nuc = NUC
# ---- populations from this run ----
tw = B_REAL['cmp']['fits']['twopop']['model']
Ds_, Df_, ff_ = tw['Ds'], tw['Df'], tw['f']
fit_all = ts.fit_model('twopop', [PIPES['all']], [CURV['all']['g']], [CURV['all']['sig']])
white_ = float(1 - fit_all['A'][0])
q2u, Sall = PIPES['all'].q2_um, PIPES['all'].S
q2e_ = PIPES['all'].q2_eff_um
log(f'populations (joint 4-band fit): D_slow {Ds_:.3g}, D_fast {Df_:.3g} um^2/s, f_fast {ff_:.2f}; '
    f'white {white_:.2f}; tau ~ {1 / (Ds_ * q2e_ * DT):.0f} / {1 / (Df_ * q2e_ * DT):.0f} frames  '
    f"(q-test verdict: {B_REAL['verdict']['OVERALL two populations']})")

# ---- Wiener filters ----
nfft = 1 << int(np.ceil(np.log2(2 * T_)))
kk = np.arange(nfft // 2 + 1, dtype=float)
def _spec(D):
    c = ts.isf(q2u, kk * DT, dict(kind='brown', D=D)) @ Sall
    c = c / c[0]
    return np.maximum(np.fft.rfft(np.r_[c, c[-2:0:-1]]).real, 0.0)
A_ = 1 - white_
S_s = A_ * (1 - ff_) * _spec(Ds_); S_f = A_ * ff_ * _spec(Df_)
S_n = np.full_like(S_s, white_)
den_ = S_s + S_f + S_n + 1e-30
H_s, H_f, H_n = S_s / den_, S_f / den_, S_n / den_
wts = np.full(len(kk), 2.0); wts[0] = wts[-1] = 1.0; wts /= nfft
units = [S_f / max((wts * S_f).sum(), 1e-30), S_s / max((wts * S_s).sum(), 1e-30), np.ones_like(S_n)]
fc = kk / nfft
with np.errstate(invalid='ignore', divide='ignore'):
    Bx = np.where(fc > 0, np.sin(np.pi * fc * HP_W) / (HP_W * np.sin(np.pi * fc)), 1.0)
hpT = (1.0 - Bx) ** 2
Mmix = np.array([[(wts * Hi ** 2 * Uj * hpT).sum() for Uj in units] for Hi in (H_f, H_s, H_n)])
Minv = np.linalg.inv(Mmix)
pur_s = float((H_s ** 2 * S_s).sum() / (H_s ** 2 * den_).sum()); pur_f = float((H_f ** 2 * S_f).sum() / (H_f ** 2 * den_).sum())
log(f'Wiener band purity (expected): slow {pur_s:.0%}, fast {pur_f:.0%}')
fq = np.fft.rfftfreq(nfft, d=DT)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for y_, l_ in ((S_s, 'slow pop.'), (S_f, 'fast pop.'), (S_n, 'white')): ax[0].loglog(fq[1:], y_[1:], label=l_)
ax[0].set_xlabel('Hz'); ax[0].legend(fontsize=7); ax[0].set_title('spectra from the fit', fontsize=9)
ax[1].semilogx(fq[1:], H_s[1:], label='H_slow'); ax[1].semilogx(fq[1:], H_f[1:], label='H_fast')
ax[1].set_xlabel('Hz'); ax[1].legend(fontsize=7); ax[1].set_title(f'Wiener filters (purity slow {pur_s:.0%}, fast {pur_f:.0%})', fontsize=9)
savefig('twostage_wiener_filters.png')

# ---- one pass over the movie in row chunks (GPU if on): drift high-pass -> Wiener bands ----
m_ = HP_W // 2
t_ok = np.arange(m_, T_ - m_)
nb = len(t_ok) // VID_STEP
hh = len(t_ok) // 2
t_sub = t_ok[::VID_SUB]
slow_frames = np.zeros((len(t_sub), H_, W_), np.float32)
hp_frames = np.zeros((len(t_sub), H_, W_), np.float32)          # drift-free signal for the q-band movie
Pf = np.zeros((nb, H_, W_), np.float32); Ps = np.zeros_like(Pf); Pn = np.zeros_like(Pf)
Ph = {k_: np.zeros((H_, W_)) for k_ in ('f1', 's1', 'n1', 'f2', 's2', 'n2')}
Hs_x, Hf_x, Hn_x = (xpu.asxp(h_)[:, None, None] for h_ in (H_s, H_f, H_n))
lo_x = xpu.asxp(np.clip(np.arange(T_) - m_, 0, T_)); hi_x = xpu.asxp(np.clip(np.arange(T_) + m_ + 1, 0, T_))
cnt_x = (hi_x - lo_x).astype(np.float64)[:, None, None]
tok_x, tsub_x = xpu.asxp(t_ok), xpu.asxp(t_sub)
def _blkpow(a):
    return xpu.asnp((a[:nb * VID_STEP] ** 2).reshape(nb, VID_STEP, *a.shape[1:]).mean(1))
for r in range(0, H_, ROW_CHUNK):
    blk = xpu.asxp(VP[:, r:r + ROW_CHUNK], dtype=np.float64)
    cs = X_.concatenate([X_.zeros((1,) + blk.shape[1:]), X_.cumsum(blk, 0)], 0)
    blk = blk - (cs[hi_x] - cs[lo_x]) / cnt_x                    # = ts.highpass_video_
    del cs
    hp_frames[:, r:r + ROW_CHUNK] = xpu.asnp(blk[tsub_x])
    blk = blk - blk.mean(0, keepdims=True)
    F_ = X_.fft.rfft(blk, n=nfft, axis=0)
    fast = X_.fft.irfft(F_ * Hf_x, n=nfft, axis=0)[:T_][tok_x]
    slow = X_.fft.irfft(F_ * Hs_x, n=nfft, axis=0)[:T_][tok_x]
    nse = X_.fft.irfft(F_ * Hn_x, n=nfft, axis=0)[:T_][tok_x]
    del F_, blk
    slow_frames[:, r:r + ROW_CHUNK] = xpu.asnp(slow[::VID_SUB])
    Pf[:, r:r + ROW_CHUNK] = _blkpow(fast); Ps[:, r:r + ROW_CHUNK] = _blkpow(slow); Pn[:, r:r + ROW_CHUNK] = _blkpow(nse)
    for k_, sl in (('1', slice(0, hh)), ('2', slice(hh, None))):
        Ph['f' + k_][r:r + ROW_CHUNK] = xpu.asnp((fast[sl] ** 2).mean(0))
        Ph['s' + k_][r:r + ROW_CHUNK] = xpu.asnp((slow[sl] ** 2).mean(0))
        Ph['n' + k_][r:r + ROW_CHUNK] = xpu.asnp((nse[sl] ** 2).mean(0))
    del fast, slow, nse
xpu.free_mem()
log(f'Wiener pass done ({time.time() - t0:.0f}s, {xpu.info()})')

# ---- maps: fast/slow RMS, fast share, half-split ----
_w = _gf(nuc.astype(float), 2)
sm2 = lambda a: _gf(np.where(nuc, a, 0.0), 2) / np.maximum(_w, 1e-6)
def share(pf, ps, pn):
    P_ = np.stack([sm2(pf), sm2(ps), sm2(pn)], 0).reshape(3, -1)
    a_ = (Minv @ P_).reshape(3, *pf.shape)
    af, as_ = np.clip(a_[0], 0, None), np.clip(a_[1], 0, None)
    return np.where(nuc, af / np.maximum(af + as_, 1e-30), np.nan)
sh = share(Pf.mean(0), Ps.mean(0), Pn.mean(0))
sh1, sh2 = share(Ph['f1'], Ph['s1'], Ph['n1']), share(Ph['f2'], Ph['s2'], Ph['n2'])
ok_ = np.isfinite(sh1) & np.isfinite(sh2)
r_half = float(np.corrcoef(sh1[ok_], sh2[ok_])[0, 1])
log(f'fast-population fraction map: median {np.nanmedian(sh):.2f}; half1 vs half2 r = {r_half:.2f} (>0.5 = pattern is real)')
fig, ax = plt.subplots(1, 4, figsize=(18, 4.3))
for a_, d_, tl in ((ax[0], np.where(nuc, np.sqrt(np.clip(sm2(Pf.mean(0)), 0, None)), np.nan), 'fast band RMS'),
                   (ax[1], np.where(nuc, np.sqrt(np.clip(sm2(Ps.mean(0)), 0, None)), np.nan), 'slow band RMS'),
                   (ax[2], sh, 'fast-population fraction'),
                   (ax[3], sh1 - sh2, f'share half1 - half2 (r = {r_half:.2f})')):
    im_ = a_.imshow(d_, cmap='viridis'); plt.colorbar(im_, ax=a_, fraction=0.046); a_.set_title(tl, fontsize=9); a_.axis('off')
savefig('twostage_movie_maps.png')

# ---- movie writers: mp4 (ffmpeg) + gif (pillow) ----
def _save(fig, update, n, name, fps):
    out = []
    ani = animation.FuncAnimation(fig, update, frames=n, interval=1000 / fps, blit=False)
    p_ = os.path.join(OUT_DIR, name + '.mp4')
    try:
        ani.save(p_, writer=animation.FFMpegWriter(fps=fps, bitrate=2400)); out.append(p_)
    except Exception as e:
        log('mp4 failed:', e)
    ani_g = animation.FuncAnimation(fig, update, frames=range(0, n, GIF_EVERY), interval=1000 * GIF_EVERY / fps, blit=False)
    p_ = os.path.join(OUT_DIR, name + '.gif')
    try:
        ani_g.save(p_, writer=animation.PillowWriter(fps=max(1, fps // GIF_EVERY))); out.append(p_)
    except Exception as e:
        log('gif failed:', e)
    plt.close(fig)
    log('[movie]', ', '.join(out))
    return out

sm1 = lambda a: np.where(nuc, _gf(a, 1), np.nan)
MOVIES = []
# movie 1: slow band
vmax = float(np.nanpercentile(np.abs(slow_frames[:, nuc]), 99))
fig, ax = plt.subplots(figsize=(5.6, 5.6))
im1 = ax.imshow(sm1(slow_frames[0]), cmap='viridis', vmin=-vmax, vmax=vmax); ax.axis('off')
plt.colorbar(im1, ax=ax, fraction=0.046, label='slow band (contrast)')
tt1 = ax.set_title('', fontsize=9)
def _u1(i):
    im1.set_data(sm1(slow_frames[i]))
    tt1.set_text(f'slow population (D ~ {Ds_:.2g} um^2/s)  t = {t_sub[i] * DT:.2f} s'); return im1, tt1
MOVIES += _save(fig, _u1, len(slow_frames), 'twostage_slow_band', VID_FPS)

# movie 2: sliding-window fast share
nw = VID_WIN // VID_STEP
frames2 = [share(Pf[i:i + nw].mean(0), Ps[i:i + nw].mean(0), Pn[i:i + nw].mean(0)) for i in range(0, nb - nw + 1)]
lo2, hi2 = np.nanpercentile(sh, 2), np.nanpercentile(sh, 98)
fig, ax = plt.subplots(figsize=(5.6, 5.6))
im2 = ax.imshow(frames2[0], cmap='viridis', vmin=lo2, vmax=hi2); ax.axis('off')
plt.colorbar(im2, ax=ax, fraction=0.046, label='fast-population fraction')
tt2 = ax.set_title('', fontsize=9)
def _u2(i):
    im2.set_data(frames2[i]); s0 = t_ok[i * VID_STEP] * DT
    tt2.set_text(f'fast fraction, window {s0:.2f}-{s0 + VID_WIN * DT:.2f} s'); return im2, tt2
MOVIES += _save(fig, _u2, len(frames2), 'twostage_fast_share', max(5, VID_FPS // 2))

# movie 3: the q bands (spatial band-pass of the drift-free frames; band order = BNAMES)
qb = {n: ts.bandpass_movie(hp_frames, PIX_BIN_M, c, w) for n, c, w in BANDS if c is not None}
fig, axs = plt.subplots(1, len(qb), figsize=(4.2 * len(qb), 4.4))
ims, lim = [], {}
for a_, (n, mv) in zip(axs, qb.items()):
    lim[n] = float(np.nanpercentile(np.abs(mv[:, NUC_IN]), 99))
    ims.append(a_.imshow(np.where(NUC_IN, mv[0], np.nan), cmap='viridis', vmin=-lim[n], vmax=lim[n]))
    rw = next(r for r in B_REAL['rows'] if r['band'] == n)
    a_.set_title(f"{n}: q_eff {rw['q_eff']:.1f}/um\nD_s {rw['Ds']:.2g}, D_f {rw['Df']:.2g}, f {rw['f']:.2f}", fontsize=8); a_.axis('off')
tt3 = fig.suptitle('', fontsize=10)
def _u3(i):
    for im_, (n, mv) in zip(ims, qb.items()): im_.set_data(np.where(NUC_IN, mv[i], np.nan))
    tt3.set_text(f'drift-free signal per q band   t = {t_sub[i] * DT:.2f} s'); return ims
MOVIES += _save(fig, _u3, len(t_sub), 'twostage_q_bands', VID_FPS)
del qb, hp_frames; gc.collect()

RESULT['movies'] = dict(D_slow=Ds_, D_fast=Df_, f_fast=ff_, white=white_, purity_slow=pur_s, purity_fast=pur_f,
                        share_median=float(np.nanmedian(sh)), r_half=r_half, files=[os.path.basename(p_) for p_ in MOVIES])
save_results()
try:
    from IPython.display import Video, Image, display
    for p_ in MOVIES:
        if p_.endswith('.mp4'): display(Video(p_, embed=True, width=480))
except Exception:
    pass
zp = shutil.make_archive('/content/twostage_q_test_outputs' if IN_COLAB else OUT_DIR, 'zip', OUT_DIR)
log(f'zipped (with movies): {zp}   ({time.time() - t0:.0f}s)')
try:
    from google.colab import files; files.download(zp)
except Exception:
    pass
