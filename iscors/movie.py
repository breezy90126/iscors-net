"""Movie processing on either backend (CuPy GPU / numpy CPU, `xpu`): preprocessing, spatial q bands,
drift high-pass, ROI 'nor1' curves with jackknife + half-split noise, and synthetic Gaussian-field
movies of any model (for the q-test calibration).

Preprocessing = divide by the temporal median, then each frame by its sigma = 4 px Gaussian blur; in
the kernel that is a spatial high-pass P(q) = 1 - exp(-q^2 s^2 / 2) (`preprocess_transfer`).
Band b: S_b(q) = S_iPSF(q) P(q)^2 H_b(q)^2, H_b a Gaussian annulus in |q| (`band_spectra`).
"""
import math

import numpy as np

from . import ipsf_kernel as ik
from . import xpu
from .models import isf

def preprocess_transfer(q2_m, sigma_px, pixel_m):
    """Linearised transfer of `frame / gaussian_filter(frame, sigma_px)`: 1 - exp(-q^2 s^2 / 2)."""
    s = sigma_px * pixel_m
    return 1.0 - np.exp(-np.asarray(q2_m) * s * s / 2.0)


def band_filter(q_um, center, width):
    """Gaussian annulus in |q| (rad/um). center None = all q (1)."""
    if center is None:
        return np.ones_like(q_um)
    return np.exp(-0.5 * ((q_um - center) / width) ** 2)


def compress_q(q2, S, n_bins=400, tail=1e-7):
    """Merge modes into n_bins bins UNIFORM IN |q| (S-weighted centres) over the support of S.
    (ik.ipsf_spectrum's bins are uniform in |q|^2 up to the camera Nyquist, far too coarse at the
    low q where a band filter varies.)"""
    q = np.sqrt(q2)
    o = np.argsort(q)
    c = np.cumsum(S[o]) / S.sum()
    qmax = q[o][min(np.searchsorted(c, 1 - tail), len(c) - 1)] * 1.0001
    m = q <= qmax
    edges = np.linspace(0, qmax, n_bins + 1)
    idx = np.clip(np.digitize(q[m], edges) - 1, 0, n_bins - 1)
    Sb = np.bincount(idx, weights=S[m], minlength=n_bins)
    Qb = np.bincount(idx, weights=S[m] * q2[m], minlength=n_bins)
    k = Sb > 0
    return Qb[k] / Sb[k], Sb[k] / Sb[k].sum()


def band_spectra(q2, S, bands, pre_sigma_px, pixel_m, n_bins=400):
    """[(name, q2, S_b)] for every band. q2 [m^-2], S: the EXACT per-mode spectrum
    (ik.ipsf_spectrum(..., n_q2_bins=None)); filters are applied per mode, then compressed."""
    q2 = np.asarray(q2, float); S = np.asarray(S, float)
    P2 = preprocess_transfer(q2, pre_sigma_px, pixel_m) ** 2 if pre_sigma_px else 1.0
    q_um = np.sqrt(q2) * 1e-6
    out = []
    for name, c, w in bands:
        Sb = S * P2 * band_filter(q_um, c, w) ** 2
        out.append((name,) + compress_q(q2, Sb, n_bins))
    return out


def preprocess_(v, sigma_px=4.0, chunk_rows=32, chunk_frames=250):
    """Same as the one-shot notebook: divide by the temporal median, then each frame by its blur
    (scipy gaussian_filter, sigma px, reflect). In place on the host array v (T, H, W); the work runs
    on the GPU when xpu.on_gpu()."""
    X = xpu.xp()
    T, H, W = v.shape
    for r in range(0, H, chunk_rows):
        blk = xpu.asxp(v[:, r:r + chunk_rows])
        med = X.median(blk, axis=0)
        v[:, r:r + chunk_rows] = xpu.asnp(blk / (med[None] + 1e-10))
    for t in range(0, T, chunk_frames):
        blk = xpu.asxp(v[t:t + chunk_frames])
        v[t:t + chunk_frames] = xpu.asnp(blk / (xpu.gaussian_filter(blk, (0, sigma_px, sigma_px)) + 1e-10))
    xpu.free_mem()
    return v


def bandpass_movie(v, pixel_m, center, width, out=None, chunk=200):
    """Spatial band-pass of every frame (Gaussian annulus in |q|, rad/um). Returns float32 movie (host)."""
    X = xpu.xp()
    T, H, W = v.shape
    ky = 2 * np.pi * np.fft.fftfreq(H, d=pixel_m)[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(W, d=pixel_m)[None, :]
    Hq = xpu.asxp(band_filter(np.sqrt(kx ** 2 + ky ** 2) * 1e-6, center, width))
    out = np.empty((T, H, W), np.float32) if out is None else out
    for s in range(0, T, chunk):
        blk = xpu.asxp(v[s:s + chunk], dtype=np.float64)
        blk = blk - blk.mean(axis=(1, 2), keepdims=True)
        out[s:s + chunk] = xpu.asnp(X.fft.irfft2(X.fft.rfft2(blk) * Hq[None], s=(H, W)))
    xpu.free_mem()
    return out


def highpass_video_(v, W, chunk_rows=16):
    """ik.highpass_video_ on either backend: in-place centred boxcar high-pass along time (shrinking edges)."""
    if not xpu.on_gpu():
        return ik.highpass_video_(v, W, chunk_rows)
    X = xpu.xp()
    m = int(W) // 2
    T = v.shape[0]
    t = np.arange(T)
    lo = xpu.asxp(np.clip(t - m, 0, T)); hi = xpu.asxp(np.clip(t + m + 1, 0, T))
    cnt = (hi - lo).astype(np.float64)
    for r in range(0, v.shape[1], chunk_rows):
        blk = xpu.asxp(v[:, r:r + chunk_rows], dtype=np.float64)
        cs = X.concatenate([X.zeros((1,) + blk.shape[1:]), X.cumsum(blk, 0)], 0)
        mean = (cs[hi] - cs[lo]) / cnt[:, None, None]
        v[:, r:r + chunk_rows] = xpu.asnp((blk - mean).astype(np.float32))
    xpu.free_mem()
    return v


def make_blocks(mask, n_side=4):
    """Split the mask into ~n_side^2 equal-count spatial blocks (x quantiles, then y quantiles)."""
    ys, xs = np.nonzero(mask)
    bid = np.zeros(len(xs), int)
    xe = np.quantile(xs, np.linspace(0, 1, n_side + 1))
    xb = np.clip(np.searchsorted(xe, xs, side='right') - 1, 0, n_side - 1)
    for i in range(n_side):
        s = xb == i
        ye = np.quantile(ys[s], np.linspace(0, 1, n_side + 1))
        bid[s] = i * n_side + np.clip(np.searchsorted(ye, ys[s], side='right') - 1, 0, n_side - 1)
    return bid


def block_sums(X, taus, bid, n_blocks, chunk=4096):
    """nor1 estimator pieces per spatial block.  X (T, N) per-pixel series of the masked pixels.
    Returns num (n_blocks, ntau) = sum_px C_hat(tau), den (n_blocks,) = sum_px C_hat(0). float64, GPU if on."""
    xp = xpu.xp()
    T = X.shape[0]
    num = xp.zeros((n_blocks, len(taus))); den = xp.zeros(n_blocks)
    for s in range(0, X.shape[1], chunk):
        dx = xpu.asxp(X[:, s:s + chunk], dtype=np.float64)
        dx = dx - dx.mean(0)
        b = xpu.asxp(bid[s:s + chunk])
        den += xp.bincount(b, (dx * dx).mean(0), minlength=n_blocks)
        for k, tau in enumerate(taus):
            num[:, k] += xp.bincount(b, (dx[:T - tau] * dx[tau:]).mean(0), minlength=n_blocks)
    num, den = xpu.asnp(num), xpu.asnp(den)
    xpu.free_mem()
    return num, den


def curve_from_blocks(num, den, drop=None):
    keep = np.ones(len(den), bool)
    if drop is not None:
        keep[drop] = False
    return num[keep].sum(0) / den[keep].sum()


def jackknife_sigma(num, den):
    n = len(den)
    loo = np.array([curve_from_blocks(num, den, i) for i in range(n)])
    return np.sqrt((n - 1) / n * ((loo - loo.mean(0)) ** 2).sum(0)), loo


def band_curves(v, mask, pixel_m, bands, taus, hp_W, n_side=4, log=print):
    """For each band: band-pass -> temporal high-pass -> trim -> nor1 ROI curve over `mask`,
    jackknife sigma over spatial blocks, and the two halves (for the half-split noise).
    v: preprocessed movie (T, H, W) float32 (not modified)."""
    T = v.shape[0]
    bid = make_blocks(mask, n_side)
    nb = int(bid.max()) + 1
    out = {}
    buf = np.empty(v.shape, np.float32)
    for name, c, w in bands:
        bandpass_movie(v, pixel_m, c, w, out=buf)
        if hp_W:
            highpass_video_(buf, hp_W)
            m = hp_W // 2
            seg = buf[m:T - m]
        else:
            seg = buf
        X = seg[:, mask]                                     # (Th, N)
        Th = X.shape[0]; h = Th // 2
        num, den = block_sums(X, taus, bid, nb)
        n1, d1 = block_sums(X[:h], taus, bid, nb)
        n2, d2 = block_sums(X[h:], taus, bid, nb)
        del X
        g = curve_from_blocks(num, den)
        sig_jk, loo = jackknife_sigma(num, den)
        g1, g2 = curve_from_blocks(n1, d1), curve_from_blocks(n2, d2)
        half = float(np.sqrt(((g1 - g2) ** 2).mean()) / 2)
        # Two noise estimates per tau, take the larger:
        #  * jackknife over spatial blocks: blind to fluctuations every block shares (the realised power
        #    of each spatial mode is a global quantity; band filters correlate pixels over ~1/width)
        #  * temporal halves: (g1 - g2)^2 / 4, smoothed over 5 neighbouring lags (one sample per lag)
        r = (g1 - g2) ** 2 / 4
        sig_half = np.sqrt(np.convolve(np.r_[r[:2][::-1], r, r[-2:][::-1]], np.ones(5) / 5, 'valid'))
        sig = np.maximum(sig_jk, sig_half)
        out[name] = dict(g=g, sig=sig, sig_jk=sig_jk, sig_half=sig_half, g1=g1, g2=g2, half_noise=half,
                         num=num, den=den, T=Th, n_px=int(mask.sum()), var=float(den.sum() / mask.sum()))
        log(f'  band {name:>8s}: G(1)={g[0]:.3f}  G(tau_max)={g[-1]:.3f}  sigma(median) {np.median(sig):.5f} '
            f'(jackknife {np.median(sig_jk):.5f}, half-split noise {half:.5f})')
    del buf
    return out


def ipsf_2d_spectrum(N, cam_px_m, bin_factor, wavelength, NA, n_medium, z_list, geometry='transmission'):
    """|FT iPSF|^2 * box^2 on the binned N x N grid (static height average), and its |q|^2 [m^-2].
    Uses a fine grid of N*bin_factor camera pixels so the binned-grid frequencies are a subset."""
    nf = N * bin_factor
    stack = ik.scalar_ipsf_stack(z_list, n_pix=nf, pixel_size=cam_px_m, wavelength=wavelength,
                                 NA=NA, n_medium=n_medium, geometry=geometry)
    box2 = ik.box_transfer(nf, bin_factor) ** 2
    S = np.zeros((nf, nf))
    for img in stack:
        S += np.abs(np.fft.fft2(img - img.mean())) ** 2 * box2
    S /= len(stack)
    idx = np.r_[0:N // 2, nf - N // 2:nf]                  # fine-grid indices of the binned grid's modes
    S2 = S[np.ix_(idx, idx)]
    k = 2 * np.pi * np.fft.fftfreq(N, d=cam_px_m * bin_factor)
    q2 = k[:, None] ** 2 + k[None, :] ** 2
    S2[0, 0] = 0.0
    return q2, S2


def synth_movie(model, q2_2d, S2d, T, dt, rng, white=0.12, contrast=0.01, M=1 << 14, chunk=256, frame_chunk=128):
    """Gaussian-field movie (T, N, N) float32 (host) = 1 + contrast * field + white noise.

    Every spatial Fourier mode q is an independent complex stationary Gaussian process with
    autocovariance S(q) F(q, t) (many independent scatterers; exact for any of the models), drawn by
    circulant embedding of length M (>= 2T). Runs on the GPU when xpu.on_gpu().
    rng: a numpy Generator (CPU) or an int seed (either backend; a seed gives xpu.rng(seed)).
    Returns (movie, info)."""
    X = xpu.xp()
    if isinstance(rng, (int, np.integer)):
        rng = xpu.rng(int(rng))
    N = q2_2d.shape[0]
    assert M >= 2 * T
    sel = np.flatnonzero(S2d.ravel() > S2d.max() * 1e-6)
    q2s = q2_2d.ravel()[sel] * 1e-12
    Ss = S2d.ravel()[sel]
    uq, inv = np.unique(np.round(q2s, 6), return_inverse=True)
    lags = np.arange(M // 2 + 1) * dt
    neg = 0.0
    lam = X.empty((len(uq), M))
    for s in range(0, len(uq), 64):
        F = xpu.asxp(isf(uq[s:s + 64], lags, model).T)       # (nq, M/2+1)
        r = X.concatenate([F, F[:, 1:M // 2][:, ::-1]], 1)
        e = X.fft.fft(r, axis=1).real
        neg = max(neg, float((X.clip(-e, 0, None).sum(1) / X.abs(e).sum(1)).max()))
        lam[s:s + 64] = X.clip(e, 0, None)
    inv_x = xpu.asxp(inv); Ss_x = xpu.asxp(Ss)
    modes = X.empty((T, len(sel)), np.complex64)
    for s in range(0, len(sel), chunk):
        j = xpu.asxp(np.arange(s, min(s + chunk, len(sel))))
        z = rng.standard_normal((len(j), M)) + 1j * rng.standard_normal((len(j), M))
        y = X.fft.fft(X.sqrt(lam[inv_x[j]] / M) * z, axis=1)[:, :T]
        modes[:, j] = (y * X.sqrt(Ss_x[j] / 2)[:, None]).T
    del lam
    field = np.empty((T, N, N), np.float32)
    sel_x = xpu.asxp(sel)
    s1 = s2 = 0.0
    for t in range(0, T, frame_chunk):
        n = min(frame_chunk, T - t)
        grid = X.zeros((n, N * N), np.complex128)
        grid[:, sel_x] = modes[t:t + n]
        f = X.fft.ifft2(grid.reshape(n, N, N)).real.astype(np.float32)
        s1 += float(f.astype(np.float64).sum()); s2 += float((f.astype(np.float64) ** 2).sum())
        field[t:t + n] = xpu.asnp(f)
    del modes
    nn = field.size
    sd = math.sqrt(max(s2 / nn - (s1 / nn) ** 2, 1e-300))
    wsd = contrast * math.sqrt(white / (1 - white)) if white else 0.0
    for s in range(0, T, 250):                              # chunked: no full-size float64 temporary
        blk = xpu.asxp(field[s:s + 250]) * np.float32(contrast / sd)
        if wsd:
            blk += (rng.standard_normal(blk.shape) * wsd).astype(np.float32)
        field[s:s + 250] = xpu.asnp(blk + np.float32(1.0))
    xpu.free_mem()
    return field, dict(neg_eig_frac=neg, n_modes=len(sel))

