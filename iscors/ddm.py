"""DDM confirmation: decay rate Gamma(q) per |q| ring, measured without the iPSF model.

* largest square crop inside the nucleus (Hann window), same drift high-pass HP_W, trimmed;
* every spatial Fourier mode a_q(t) of the crop is followed in time (differential dynamic microscopy);
* per |q| ring: 'nor1' curve G(tau) = sum_q C_q(tau) / sum_q C_q(0); its kernel uses the ring's OWN q
  values weighted by the MEASURED power (no iPSF model);
* two-population fit per ring -> Gamma = D q^2 per population (SE: jackknife over angular sectors of
  independent modes, and curvature);
* Gamma vs q: power law (nu) and Gamma = D q^2 + k, compared by chi2.
Also: measured spatial spectrum vs the scalar-iPSF x preprocessing model, and the data-driven q_eff of
the four bands vs the kernel's q_eff.
"""
import math

import numpy as np

from . import xpu
from .models import Pipe
from .movie import band_filter, highpass_video_, jackknife_sigma, preprocess_transfer
from .qtest import per_band_twopop, wls_slope

RING_W = 0.8              # ring width (rad/um)
Q_RANGE = (3.0, 14.0)     # rings analysed (rad/um); the iPSF passband is ~4-13
MAXL = 256                # largest crop side (binned px)
SECTORS = 8               # angular sectors = jackknife groups (modes are independent)
ERODE = 2


def largest_square(nuc, erode=ERODE, maxl=MAXL):
    """(y0, x0, L): the largest square inside the (eroded) mask, closest to its centroid."""
    from scipy.ndimage import binary_erosion
    m = binary_erosion(nuc, iterations=erode) if erode else nuc
    ii = np.pad(np.cumsum(np.cumsum(m.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
    for L in range(min(maxl, *m.shape) // 2 * 2, 31, -2):
        tot = ii[L:, L:] - ii[:-L, L:] - ii[L:, :-L] + ii[:-L, :-L]
        ys, xs = np.nonzero(tot == L * L)
        if len(ys):
            cy, cx = np.mean(np.nonzero(m), 1)
            k = int(np.argmin((ys + L / 2 - cy) ** 2 + (xs + L / 2 - cx) ** 2))
            return int(ys[k]), int(xs[k]), L
    raise ValueError('no square fits inside the nucleus mask')


def mode_acfs(v, nuc, pixel_m, taus, hp_W, log=print):
    """Per-mode nor1 pieces (full record and both halves) of every mode with |q| in the analysed range."""
    X = xpu.xp()
    y0, x0, L = largest_square(nuc)
    log(f'DDM crop: {L}x{L} px at (y={y0}, x={x0})  = {L * pixel_m * 1e6:.1f} um;  '
        f'q step {2 * np.pi / (L * pixel_m) * 1e-6:.3f} rad/um')
    crop = np.ascontiguousarray(v[:, y0:y0 + L, x0:x0 + L], dtype=np.float32)
    highpass_video_(crop, hp_W)
    m = hp_W // 2
    crop = crop[m:crop.shape[0] - m]
    Teff = crop.shape[0]; hT = Teff // 2
    win = xpu.asxp(np.outer(np.hanning(L), np.hanning(L)).astype(np.float32))
    ky = 2 * np.pi * np.fft.fftfreq(L, d=pixel_m); kx = 2 * np.pi * np.fft.rfftfreq(L, d=pixel_m)
    QX, QY = np.meshgrid(kx, ky)
    qm = np.sqrt(QX ** 2 + QY ** 2) * 1e-6
    ang = np.mod(np.arctan2(QY, QX), np.pi)
    sel = (qm >= Q_RANGE[0] - RING_W) & (qm <= 30.0) & ~((QX == 0) & (QY < 0))   # half plane, no duplicates
    sel_idx = np.flatnonzero(sel.ravel())
    modes = X.empty((Teff, len(sel_idx)), np.complex64)
    sel_x = xpu.asxp(sel_idx)
    for s in range(0, Teff, 250):
        blk = xpu.asxp(crop[s:s + 250])
        blk = blk - blk.mean(axis=(1, 2), keepdims=True)
        F_ = X.fft.rfft2(blk * win[None]).reshape(blk.shape[0], -1)
        modes[s:s + 250] = F_[:, sel_x].astype(np.complex64)
    del crop

    def _acf(a):
        a = a - a.mean(0, keepdims=True)
        T = a.shape[0]
        c0 = (a.real ** 2 + a.imag ** 2).mean(0)
        c = X.stack([(a[:T - t] * X.conj(a[t:])).real.mean(0) for t in taus], 1)
        return xpu.asnp(c), xpu.asnp(c0)
    out = {k: [] for k in ('C', 'C0', 'C1', 'C01', 'C2', 'C02')}
    for s in range(0, len(sel_idx), 4096):
        a = modes[:, s:s + 4096].astype(np.complex128)
        for (kc, kz), seg in ((('C', 'C0'), a), (('C1', 'C01'), a[:hT]), (('C2', 'C02'), a[hT:])):
            c_, z_ = _acf(seg); out[kc].append(c_); out[kz].append(z_)
    del modes
    xpu.free_mem()
    out = {k: np.concatenate(v_) for k, v_ in out.items()}
    av = ang.ravel()[sel_idx]
    out.update(q=qm.ravel()[sel_idx], sector=np.minimum((av / np.pi * SECTORS).astype(int), SECTORS - 1),
               Teff=Teff, crop=dict(L=L, y0=y0, x0=x0))
    return out


def spectrum_check(md, Q2X, SX, pre_sigma_px, pixel_m, bands, pipes, log=print):
    """Measured power per |q| vs scalar iPSF x preprocessing, and data-driven band q_eff."""
    qv, C0 = md['q'], md['C0']
    edges = np.arange(0.0, 30.0 + 1e-9, 0.25)
    nb = len(edges) - 1
    ib = np.digitize(qv, edges) - 1
    cnt = np.bincount(ib, minlength=nb).astype(float)
    Pm = np.bincount(ib, C0, minlength=nb) / np.maximum(cnt, 1)
    floor = float(np.median(C0[qv > 18.0])) if (qv > 18.0).any() else 0.0
    qx_um = np.sqrt(Q2X) * 1e-6
    mod_w = SX * preprocess_transfer(Q2X, pre_sigma_px, pixel_m) ** 2
    ibm = np.digitize(qx_um, edges) - 1; ok = (ibm >= 0) & (ibm < nb)
    cntm = np.bincount(ibm[ok], minlength=nb).astype(float)
    Pmod = np.bincount(ibm[ok], mod_w[ok], minlength=nb) / np.maximum(cntm, 1)
    qc = 0.5 * (edges[1:] + edges[:-1])
    sig_meas = np.clip(Pm - floor, 0, None)
    pk = (qc > 3) & (qc < 14)
    Pmod_n = Pmod / Pmod[pk].max() * sig_meas[pk].max()
    rows = []
    sig_mode = np.clip(C0 - floor, 0, None)
    for n, c_, w_ in bands:
        if c_ is None:
            continue
        h2 = band_filter(qv, c_, w_) ** 2
        q_data = math.sqrt((sig_mode * h2 * qv ** 2).sum() / max((sig_mode * h2).sum(), 1e-30))
        rows.append(dict(band=n, q_eff_kernel=math.sqrt(pipes[n].q2_eff_um), q_eff_data=q_data))
        log(f'  band {n:>6s}: q_eff kernel {rows[-1]["q_eff_kernel"]:.2f}  vs  measured-spectrum {q_data:.2f} rad/um')
    return dict(rows=rows, floor=floor, qc=qc, P_meas=Pm, P_signal=sig_meas, P_model=Pmod_n)


def ring_fits(md, taus, dt, hp_W, log=print, procs=1):
    """Ring curves (jackknife groups = angular sectors) and the per-ring two-population fits."""
    qv, sector = md['q'], md['sector']
    C, C0, C1, C01, C2, C02 = (md[k] for k in ('C', 'C0', 'C1', 'C01', 'C2', 'C02'))
    redges = np.arange(Q_RANGE[0], Q_RANGE[1] + 1e-9, RING_W)
    rings, pipes, names = {}, [], []
    for i in range(len(redges) - 1):
        mk = (qv >= redges[i]) & (qv < redges[i + 1])
        if mk.sum() < 4 * SECTORS:
            continue
        num = np.stack([np.bincount(sector[mk], C[mk, k], minlength=SECTORS) for k in range(len(taus))], 1)
        den = np.bincount(sector[mk], C0[mk], minlength=SECTORS)
        g = num.sum(0) / den.sum()
        g1 = C1[mk].sum(0) / C01[mk].sum(); g2 = C2[mk].sum(0) / C02[mk].sum()
        sjk, _ = jackknife_sigma(num, den)
        r_ = (g1 - g2) ** 2 / 4
        sh_ = np.sqrt(np.convolve(np.r_[r_[:2][::-1], r_, r_[-2:][::-1]], np.ones(5) / 5, 'valid'))
        nm = f'r{0.5 * (redges[i] + redges[i + 1]):.1f}'
        rings[nm] = dict(g=g, sig=np.maximum(sjk, sh_), num=num, den=den, n_modes=int(mk.sum()))
        pipes.append(Pipe(taus, md['Teff'], dt, (qv[mk] * 1e6) ** 2, np.clip(C0[mk], 1e-30, None), hp_W=hp_W))
        names.append(nm)
    log(f'{len(names)} rings {names[0]}..{names[-1]} rad/um')
    rows = per_band_twopop(pipes, rings, names, log=log, procs=procs)
    return rings, pipes, names, rows


def gamma_q(rows, taus, dt, log=print):
    """Gamma(q) per population: power-law exponent nu and the D q^2 + k fit, with a reading."""
    dtau = (1.0 / (3 * max(taus) * dt), 1.0 / dt)                 # rates the lag window can resolve (1/s)
    out = {}
    for key, sek, lab in (('Ds', 'se_log10Ds', 'slow'), ('Df', 'se_log10Df', 'fast')):
        q = np.array([r['q_eff'] for r in rows]); D = np.array([r[key] for r in rows])
        se = np.array([r[sek] for r in rows])
        G = D * q ** 2
        ok = (G > dtau[0]) & (G < dtau[1]) & np.isfinite(se) & (se < 0.5)
        nu, se_nu = wls_slope(np.log10(q[ok]), np.log10(G[ok]), se[ok])
        sG = G * math.log(10) * se
        A_ = np.stack([q[ok] ** 2, np.ones(ok.sum())], 1) / sG[ok, None]
        b_ = G[ok] / sG[ok]
        try:
            coef, *_ = np.linalg.lstsq(A_, b_, rcond=None)
            cov = np.linalg.inv(A_.T @ A_)
            red = float(((A_ @ coef - b_) ** 2).sum() / max(ok.sum() - 2, 1))
            cse = np.sqrt(np.diag(cov) * max(red, 1.0))
        except Exception:                                            # noqa: BLE001
            coef, cse = np.full(2, np.nan), np.full(2, np.nan)
        kfrac9 = coef[1] / (coef[0] * 81 + coef[1]) if np.isfinite(coef).all() else np.nan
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
        out[lab] = dict(nu=nu, se_nu=se_nu, D=float(coef[0]), se_D=float(cse[0]), k=float(coef[1]), se_k=float(cse[1]),
                        k_share_at_q9=float(kfrac9), n_rings=int(ok.sum()), chi2_powerlaw=chi_pl, chi2_Dq2k=chi_lin,
                        verdict=verdict, q=q, Gamma=G, se=se, ok=ok)
        log(f'{lab:5s}: Gamma ~ q^nu, nu = {nu:.2f} ± {se_nu:.2f}  |  Gamma = D q^2 + k: D = {coef[0]:.3g} ± {cse[0]:.2g} '
            f'um^2/s, k = {coef[1]:.3g} ± {cse[1]:.2g} 1/s (q-independent share at q=9: {kfrac9:.0%})  [{ok.sum()} rings]  '
            f'chi2 power-law {chi_pl:.1f} vs D q^2 + k {chi_lin:.1f}  -> {verdict}')
    return out
