# ===== 補丁：DDM 確認 —— 直接量每個 |q| 環的衰減速率 Γ(q)，不經 iPSF kernel =====
# 貼在 iscors_twostage_q_test.ipynb 最後（整本跑完後）。只用記憶體裡的 VP / NUC / HP_W / DT / PIX_BIN_M / Q2X, SX。
#
# Why: the band test found D_app falling with q (Gamma ~ q^1 instead of q^2) for BOTH populations. The band
# kernels use the scalar-iPSF spectrum S(q); this cell removes that dependence:
#   * a square crop fully inside the nucleus (Hann window), drift high-pass (same HP_W), trimmed;
#   * every spatial Fourier mode a_q(t) of the crop is followed in time (differential dynamic microscopy);
#   * per |q| ring: 'nor1' curve G(tau) = sum_q C_q(tau) / sum_q C_q(0)  (same estimator as before),
#     its kernel uses the ring's OWN q values weighted by the MEASURED power, so no iPSF model enters;
#   * two-population fit per ring -> Gamma_slow(q) = D_s q^2, Gamma_fast(q) = D_f q^2 (+ SEs: jackknife over
#     8 angular sectors of independent modes, and curvature);
#   * Gamma vs q: power law (slope nu) and Gamma = D q^2 + k (linear in q^2) per population.
# Reading: nu ~ 2 and k ~ 0 -> diffusion.  nu < 2: either a power law (nu ~ 1 = directed / ballistic-like) or
# D q^2 + k (part of the decorrelation does not depend on lateral q: in-place / axial / conformational).
# Over q ~ 6-13 rad/um these two can look alike: the cell compares their chi2 and says so when it cannot tell.
# Also: measured spatial power spectrum vs the scalar-iPSF model, and data-driven q_eff of the 4 bands vs the
# kernel's q_eff (if they agree, the band test's q axis was right).
# Outputs: ddm_gamma_q.png, ddm_spectrum_check.png, ddm_ring_fits.png, ddm_results.json, results.json['DDM'], zip.

DDM_RING_W  = 0.8              # ring width (rad/um)
DDM_Q_RANGE = (3.0, 14.0)      # rings analysed (rad/um); the iPSF passband is ~4-13
DDM_MAXL    = 256              # largest crop side (binned px)
DDM_SECTORS = 8                # angular sectors = jackknife groups (modes are independent)
DDM_ERODE   = 2

t0 = time.time()
X_ = xpu.xp()
from scipy.ndimage import binary_erosion as _be
# ---- largest square inside the nucleus ----
_m = _be(NUC, iterations=DDM_ERODE) if DDM_ERODE else NUC
_ii = np.pad(np.cumsum(np.cumsum(_m.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
y0 = x0 = L = None
for L_ in range(min(DDM_MAXL, *_m.shape) // 2 * 2, 31, -2):
    tot = _ii[L_:, L_:] - _ii[:-L_, L_:] - _ii[L_:, :-L_] + _ii[:-L_, :-L_]
    ys, xs = np.nonzero(tot == L_ * L_)
    if len(ys):
        cy, cx = np.mean(np.nonzero(_m), 1)
        k_ = int(np.argmin((ys + L_ / 2 - cy) ** 2 + (xs + L_ / 2 - cx) ** 2))
        y0, x0, L = int(ys[k_]), int(xs[k_]), L_
        break
assert L, 'no square fits inside the nucleus mask'
log(f'DDM crop: {L}x{L} px at (y={y0}, x={x0})  = {L * PIX_BIN_M * 1e6:.1f} um;  q step {2 * np.pi / (L * PIX_BIN_M) * 1e-6:.3f} rad/um')

# ---- drift high-pass (same filter/trim as the band test), Hann window, rfft2 of every frame ----
crop = np.ascontiguousarray(VP[:, y0:y0 + L, x0:x0 + L], dtype=np.float32)
ts.highpass_video_(crop, HP_W)
m_ = HP_W // 2
crop = crop[m_:crop.shape[0] - m_]
Teff = crop.shape[0]; hT = Teff // 2
win = xpu.asxp(np.outer(np.hanning(L), np.hanning(L)).astype(np.float32))
ky = 2 * np.pi * np.fft.fftfreq(L, d=PIX_BIN_M); kx = 2 * np.pi * np.fft.rfftfreq(L, d=PIX_BIN_M)
QX, QY = np.meshgrid(kx, ky)
qm = np.sqrt(QX ** 2 + QY ** 2) * 1e-6                          # rad/um, shape (L, L//2+1)
ang = np.mod(np.arctan2(QY, QX), np.pi)
sel = (qm >= DDM_Q_RANGE[0] - DDM_RING_W) & (qm <= 30.0) & ~((QX == 0) & (QY < 0))   # half plane, no duplicates
sel_idx = np.flatnonzero(sel.ravel())
modes = X_.empty((Teff, len(sel_idx)), np.complex64)
sel_x = xpu.asxp(sel_idx)
for s in range(0, Teff, 250):
    blk = xpu.asxp(crop[s:s + 250])
    blk = blk - blk.mean(axis=(1, 2), keepdims=True)
    F_ = X_.fft.rfft2(blk * win[None]).reshape(blk.shape[0], -1)
    modes[s:s + 250] = F_[:, sel_x].astype(np.complex64)
del crop
# ---- per-mode nor1 pieces for the full record and both halves ----
def _mode_acf(a, taus):
    a = a - a.mean(0, keepdims=True)
    T = a.shape[0]
    c0 = (a.real ** 2 + a.imag ** 2).mean(0)
    c = X_.stack([(a[:T - t] * X_.conj(a[t:])).real.mean(0) for t in taus], 1)
    return xpu.asnp(c), xpu.asnp(c0)
C, C0, C1, C01, C2, C02 = [], [], [], [], [], []
for s in range(0, len(sel_idx), 4096):
    a = modes[:, s:s + 4096].astype(np.complex128)
    for (cc, cz), seg in (((C, C0), a), ((C1, C01), a[:hT]), ((C2, C02), a[hT:])):
        c_, z_ = _mode_acf(seg, TAUS); cc.append(c_); cz.append(z_)
del modes, a; xpu.free_mem()
C, C0, C1, C01, C2, C02 = (np.concatenate(x) for x in (C, C0, C1, C01, C2, C02))
qv = qm.ravel()[sel_idx]; av = ang.ravel()[sel_idx]
sector = np.minimum((av / np.pi * DDM_SECTORS).astype(int), DDM_SECTORS - 1)
log(f'mode ACFs: {len(qv)} modes, T_eff {Teff}  ({time.time() - t0:.0f}s, {xpu.info()})')

# ---- measured spatial spectrum vs the scalar-iPSF model; white floor from q > 18 rad/um ----
edges = np.arange(0.0, 30.0 + 1e-9, 0.25)
ib = np.digitize(qv, edges) - 1
nb_ = len(edges) - 1
cnt = np.bincount(ib, minlength=nb_).astype(float)
Pm = np.bincount(ib, C0, minlength=nb_) / np.maximum(cnt, 1)
floor = float(np.median(C0[qv > 18.0])) if (qv > 18.0).any() else 0.0
qx_um = np.sqrt(Q2X) * 1e-6
mod_w = SX * ts.preprocess_transfer(Q2X, PRE_SIGMA_PX, PIX_BIN_M) ** 2
ibm = np.digitize(qx_um, edges) - 1; ok_ = (ibm >= 0) & (ibm < nb_)
cntm = np.bincount(ibm[ok_], minlength=nb_).astype(float)
Pmod = np.bincount(ibm[ok_], mod_w[ok_], minlength=nb_) / np.maximum(cntm, 1)
qc = 0.5 * (edges[1:] + edges[:-1])
sig_meas = np.clip(Pm - floor, 0, None)
pk_ = (qc > 3) & (qc < 14)
Pmod_n = Pmod / Pmod[pk_].max() * sig_meas[pk_].max()
# data-driven q_eff of the band filters vs the kernel's
SPEC_ROWS = []
sig_mode = np.clip(C0 - floor, 0, None)
for n, c_, w_ in BANDS:
    if c_ is None:
        continue
    h2 = ts.band_filter(qv, c_, w_) ** 2
    q_data = math.sqrt((sig_mode * h2 * qv ** 2).sum() / max((sig_mode * h2).sum(), 1e-30))
    SPEC_ROWS.append(dict(band=n, q_eff_kernel=math.sqrt(PIPES[n].q2_eff_um), q_eff_data=q_data))
    log(f'  band {n:>6s}: q_eff kernel {SPEC_ROWS[-1]["q_eff_kernel"]:.2f}  vs  measured-spectrum {q_data:.2f} rad/um')
fig, ax = plt.subplots(1, 1, figsize=(6.5, 4))
ax.semilogy(qc, Pm, 'k.', ms=3, label='measured power per mode')
ax.axhline(floor, color='gray', ls=':', label='white floor (q > 18)')
ax.semilogy(qc, sig_meas, 'C0-', label='measured - floor')
ax.semilogy(qc, Pmod_n, 'C1--', label='scalar iPSF x preprocessing (scaled)')
ax.set_xlabel('|q| [rad/um]'); ax.set_ylabel('power'); ax.set_xlim(0, 25); ax.legend(fontsize=7)
ax.set_title('spatial spectrum: data vs kernel model', fontsize=9)
savefig('ddm_spectrum_check.png')

# ---- ring curves (jackknife groups = angular sectors) ----
redges = np.arange(DDM_Q_RANGE[0], DDM_Q_RANGE[1] + 1e-9, DDM_RING_W)
RINGS, RPIPES, RNAMES = {}, [], []
for i in range(len(redges) - 1):
    mk = (qv >= redges[i]) & (qv < redges[i + 1])
    if mk.sum() < 4 * DDM_SECTORS:
        continue
    num = np.stack([np.bincount(sector[mk], C[mk, k], minlength=DDM_SECTORS) for k in range(len(TAUS))], 1)
    den = np.bincount(sector[mk], C0[mk], minlength=DDM_SECTORS)
    g = num.sum(0) / den.sum()
    g1 = C1[mk].sum(0) / C01[mk].sum(); g2 = C2[mk].sum(0) / C02[mk].sum()
    sjk, _ = ts.jackknife_sigma(num, den)
    r_ = (g1 - g2) ** 2 / 4
    sh_ = np.sqrt(np.convolve(np.r_[r_[:2][::-1], r_, r_[-2:][::-1]], np.ones(5) / 5, 'valid'))
    nm = f'r{0.5 * (redges[i] + redges[i + 1]):.1f}'
    RINGS[nm] = dict(g=g, sig=np.maximum(sjk, sh_), num=num, den=den, n_modes=int(mk.sum()))
    # kernel = this ring's own modes, weighted by their measured power (no iPSF model)
    RPIPES.append(ts.Pipe(TAUS, Teff, DT, (qv[mk] * 1e6) ** 2, np.clip(C0[mk], 1e-30, None), hp_W=HP_W))
    RNAMES.append(nm)
log(f'{len(RNAMES)} rings {RNAMES[0]}..{RNAMES[-1]} rad/um')
ROWS = ts.per_band_twopop(RPIPES, RINGS, RNAMES, log=log, procs=PROCS)

# ---- Gamma(q) per population ----
dtau = (1.0 / (3 * max(TAUS) * DT), 1.0 / DT)                    # rates the lag window can resolve (1/s)
def _gam(rows, key, sek):
    q = np.array([r['q_eff'] for r in rows]); D = np.array([r[key] for r in rows]); se = np.array([r[sek] for r in rows])
    G = D * q ** 2                                               # 1/s  (D um^2/s, q rad/um)
    ok = (G > dtau[0]) & (G < dtau[1]) & np.isfinite(se) & (se < 0.5)
    return q, G, se, ok
DDM = dict(crop=dict(L=L, y0=y0, x0=x0), spectrum=SPEC_ROWS, rows=ROWS, white_floor=floor)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for key, sek, col, lab in (('Ds', 'se_log10Ds', 'C0', 'slow'), ('Df', 'se_log10Df', 'C3', 'fast')):
    q, G, se, ok = _gam(ROWS, key, sek)
    nu, se_nu = ts.wls_slope(np.log10(q[ok]), np.log10(G[ok]), se[ok])
    # Gamma = D q^2 + k  (weighted linear least squares in q^2; sigma_Gamma = G ln10 se)
    sG = G * math.log(10) * se
    A_ = np.stack([q[ok] ** 2, np.ones(ok.sum())], 1) / sG[ok, None]
    b_ = G[ok] / sG[ok]
    try:
        coef, res_, *_ = np.linalg.lstsq(A_, b_, rcond=None)
        cov = np.linalg.inv(A_.T @ A_)
        red = float(((A_ @ coef - b_) ** 2).sum() / max(ok.sum() - 2, 1))
        cse = np.sqrt(np.diag(cov) * max(red, 1.0))
    except Exception:
        coef, cse = np.full(2, np.nan), np.full(2, np.nan)
    kfrac9 = coef[1] / (coef[0] * 81 + coef[1]) if np.isfinite(coef).all() else np.nan
    # which 2-parameter law describes Gamma(q) better? chi2 of both in Gamma space
    w_ = 1 / sG[ok] ** 2
    a_pl = (w_ * np.log(G[ok]) - w_ * nu * np.log(q[ok])).sum() / w_.sum()
    chi_pl = float((w_ * (G[ok] - np.exp(a_pl) * q[ok] ** nu) ** 2).sum())
    chi_lin = float((w_ * (G[ok] - coef[0] * q[ok] ** 2 - coef[1]) ** 2).sum())
    k_sig = coef[1] > 2 * cse[1]
    if abs(nu - 2) <= max(2 * se_nu, 0.3) and not k_sig:
        verdict = 'diffusive (Gamma ~ q^2)'
    elif chi_pl - chi_lin > 4 and k_sig:
        verdict = 'diffusion + q-independent decay (D q^2 + k fits better)'
    elif chi_lin - chi_pl > 4:
        verdict = f'power law Gamma ~ q^{nu:.1f} fits better' + (' (directed / ballistic-like)' if abs(nu - 1) <= 0.3 else '')
    else:
        verdict = (f'Gamma ~ q^{nu:.1f} and D q^2 + k fit equally well over this q range '
                   '(cannot tell directed motion from in-place decay here)')
    DDM[lab] = dict(nu=nu, se_nu=se_nu, D=float(coef[0]), se_D=float(cse[0]), k=float(coef[1]), se_k=float(cse[1]),
                    k_share_at_q9=float(kfrac9), n_rings=int(ok.sum()), chi2_powerlaw=chi_pl, chi2_Dq2k=chi_lin,
                    verdict=verdict)
    log(f'{lab:5s}: Gamma ~ q^nu, nu = {nu:.2f} ± {se_nu:.2f}  |  Gamma = D q^2 + k: D = {coef[0]:.3g} ± {cse[0]:.2g} um^2/s, '
        f'k = {coef[1]:.3g} ± {cse[1]:.2g} 1/s (q-independent share at q=9: {kfrac9:.0%})  [{ok.sum()} rings]  '
        f'chi2 power-law {chi_pl:.1f} vs D q^2 + k {chi_lin:.1f}  -> {verdict}')
    ax[0].errorbar(q[ok], G[ok], yerr=[G[ok] - G[ok] / 10 ** se[ok], G[ok] * 10 ** se[ok] - G[ok]], fmt='o', color=col,
                   capsize=2, label=f'{lab}: nu = {nu:.2f} ± {se_nu:.2f}')
    ax[0].plot(q[~ok], G[~ok], 'x', color=col, alpha=0.4)
    qq = np.linspace(q.min(), q.max(), 50)
    ax[0].plot(qq, coef[0] * qq ** 2 + coef[1], '-', color=col, lw=0.8)
    ax[1].errorbar(q, [r['f'] for r in ROWS], yerr=[r['se_f'] for r in ROWS], fmt='o', color='k', capsize=2) if lab == 'slow' else None
qq = np.linspace(DDM_Q_RANGE[0], DDM_Q_RANGE[1], 20)
for p_, ls in ((2, ':'), (1, '--')):
    G9 = DDM['fast']['D'] * 81 + DDM['fast']['k'] if np.isfinite(DDM['fast']['D']) else 300
    ax[0].plot(qq, G9 * (qq / 9) ** p_, 'k' + ls, lw=0.7, label=f'slope {p_}')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('|q| [rad/um]'); ax[0].set_ylabel('Gamma [1/s]')
ax[0].legend(fontsize=7); ax[0].set_title('DDM: decay rate per ring (x = outside the lag window)', fontsize=9)
ax[1].set_xlabel('|q| [rad/um]'); ax[1].set_ylabel('fast fraction f'); ax[1].set_title('fast fraction per ring', fontsize=9)
savefig('ddm_gamma_q.png')
n_ = len(RNAMES); nc = min(6, n_); nr = int(math.ceil(n_ / nc))
fig, axs = plt.subplots(nr, nc, figsize=(3 * nc, 2.6 * nr), sharey=True)
for j, (nm, p_) in enumerate(zip(RNAMES, RPIPES)):
    a_ = np.ravel(axs)[j]; r_ = ROWS[j]
    a_.errorbar(TAUS, RINGS[nm]['g'], yerr=RINGS[nm]['sig'], fmt='k.', ms=3)
    m2 = dict(kind='twopop', Ds=r_['Ds'], Df=r_['Df'], f=r_['f'])
    a_.plot(TAUS, r_['A'] * p_.expected(m2), 'r-', lw=0.8)
    a_.set_xscale('log'); a_.set_title(f"{nm}: rms/noise {r_['rms_over_noise']:.1f}", fontsize=7)
savefig('ddm_ring_fits.png')

RESULT['DDM'] = DDM
save_results()
json.dump(DDM, open(os.path.join(OUT_DIR, 'ddm_results.json'), 'w'), indent=1, default=float)
log('\n'.join([
    '| population | nu (Gamma ~ q^nu) | D [um^2/s] (Gamma = D q^2 + k) | k [1/s] | q-indep. share at q=9 | reading |',
    '|---|---|---|---|---|---|'] + [
    f"| {lab} | {DDM[lab]['nu']:.2f} ± {DDM[lab]['se_nu']:.2f} | {DDM[lab]['D']:.3g} ± {DDM[lab]['se_D']:.2g} | "
    f"{DDM[lab]['k']:.3g} ± {DDM[lab]['se_k']:.2g} | {DDM[lab]['k_share_at_q9']:.0%} | {DDM[lab]['verdict']} |"
    for lab in ('slow', 'fast')]))
zp = shutil.make_archive('/content/twostage_q_test_outputs' if IN_COLAB else OUT_DIR, 'zip', OUT_DIR)
log(f'zipped: {zp}   (DDM {time.time() - t0:.0f}s)')
try:
    from google.colab import files; files.download(zp)
except Exception:
    pass
