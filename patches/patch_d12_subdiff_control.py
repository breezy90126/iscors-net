# ===== D12 補丁：真實資料上「雙族群 vs 單一 subdiffusion」模型比較 =====
# Run in iscors_one_shot_diagnostics.ipynb AFTER D6 and D9 (needs CACHE['G_hp'...], CACHE['d6_good_map'],
# CACHE['d6_q2S']). Same iPSF spectrum, same finite-T + high-pass expected estimator as the D9 kernel.
#   (a) two Brownian populations: g = a_f K(D_f) + a_s K(D_s)            (white = 1 - a_f - a_s)
#   (b) one subdiffusion (Gaussian / fBm): C(t) = sum_q S(q) exp(-q^2 K t^alpha), amplitude A (white = 1 - A)
# Score: rms residual vs half-split noise, and BIC with that noise (k = 4 vs 3, n = len(RECON_TAUS)).
# Also prints the CONTIN peak signature that the simulation control (docs/subdiff_control_2026-12-08)
# found to separate the hypotheses: single subdiffusion -> a comb of ~decade-spaced peaks (~1 and ~10
# um^2/s plus edge bumps) that changes with lambda; two populations -> two lambda-stable peaks with an
# empty valley near 1 um^2/s.
import math

D12_ALPHAS = np.round(np.arange(0.10, 1.0001, 0.025), 3)


@guard('D12')
def _d12():
    _d6_kernel()
    q2, S, D_grid, dt = CACHE['d6_q2S']
    q2e = ik.effective_q2(q2, S)
    D_um = D_grid * 1e12
    out = {}
    for tag, keys, T_, hpw in (
            ('high-passed (D9)', ('G_hp', 'G1_hp', 'G2_hp', 'C0_hp', 'C0_1_hp', 'C0_2_hp'), CACHE['T_hp'], HP_W),
            ('original (D6)', ('G', 'G1', 'G2', 'C0', 'C0_1', 'C0_2'), CACHE['T'], None)):
        m = CACHE.get('d6_good_map', CACHE['nuc'])
        g, n_px = ik.roi_curve(CACHE[keys[0]], CACHE[keys[3]], m)
        g1, _ = ik.roi_curve(CACHE[keys[1]], CACHE[keys[4]], m)
        g2, _ = ik.roi_curve(CACHE[keys[2]], CACHE[keys[5]], m)
        noise = float(np.sqrt(((g1 - g2) ** 2).mean()) / 2.0)
        K, _ = ik.ipsf_kernel(RECON_TAUS, dt, q2, S, D=D_grid, T=T_, highpass_W=hpw)
        # (a) two populations: exhaustive over grid pairs, least squares amplitudes
        best2 = None
        for i in range(len(D_um)):
            for j in range(i + 1, len(D_um)):
                X = K[:, [i, j]]
                a, *_ = np.linalg.lstsq(X, g, rcond=None)
                if (a < 0).any() or a.sum() > 1: continue
                r = float(np.sqrt(((X @ a - g) ** 2).mean()))
                if best2 is None or r < best2[0]: best2 = (r, D_um[i], D_um[j], a)
        # (b) single subdiffusion on an (alpha, K) grid, same expected estimator
        L = T_ + (hpw or 0) + 4
        lags = np.arange(L) * dt
        best1 = None
        for al in D12_ALPHAS:
            tq = np.logspace(np.log10(0.05), np.log10(5000), 70) * dt
            for Kc in 1.0 / ((q2e * 1e-12) * tq ** al):
                c = np.exp(-np.outer(lags ** al * Kc, q2 * 1e-12)) @ S
                if hpw:
                    e = ik.finite_t_expected(ik.highpass_acf(c, hpw)[:T_], RECON_TAUS, T_)
                else:
                    e = ik.finite_t_expected(c[:T_], RECON_TAUS, T_)
                A = float(np.clip((e @ g) / (e @ e), 0, 1))
                r = float(np.sqrt(((A * e - g) ** 2).mean()))
                if best1 is None or r < best1[0]: best1 = (r, al, Kc, A)
        n = len(g)
        chi2 = lambda r: n * (r / noise) ** 2
        dbic = (chi2(best1[0]) + 3 * math.log(n)) - (chi2(best2[0]) + 4 * math.log(n))
        print(f'\n--- {tag}: filtered nucleus ({n_px} px), half-split noise {noise:.5f} ---')
        print(f'  two populations : D_s={best2[1]:.3g}, D_f={best2[2]:.3g} um^2/s, a_s={best2[3][0]:.2f}, '
              f'a_f={best2[3][1]:.2f}, white={1 - best2[3].sum():.2f} | rms {best2[0]:.5f} ({best2[0] / noise:.1f}x noise)')
        print(f'  single subdiff  : alpha={best1[1]:.3f}, K={best1[2]:.4g} um^2 s^-a '
              f'(D*(1ms)={best1[2] * 1e-3 ** (best1[1] - 1):.3g}, D*(5ms)={best1[2] * 5e-3 ** (best1[1] - 1):.3g}), '
              f'A={best1[3]:.2f} | rms {best1[0]:.5f} ({best1[0] / noise:.1f}x noise)')
        print(f'  dBIC = BIC(single) - BIC(two) = {dbic:+.1f}   (> +10: strong for two populations; < -10: for single subdiffusion)')
        # CONTIN signature (same lambdas as D6)
        for lam in D6_LAMBDAS:
            p, nug = ik.invert_kernel(g, K, lam=lam, return_nugget=True)
            s = ik.spectrum_summary(p, D_um)
            pk = s['peak_D']; ms = np.array(s['peak_mass'])
            w_ = (pk >= 0.09) & (pk <= 100)
            print(f'  CONTIN lam={lam:.0e}: peaks in 0.09-100 um^2/s {np.round(pk[w_], 3)} (mass {np.round(ms[w_], 2)}); '
                  f'all peaks {np.round(pk, 3)}')
        out[tag] = dict(noise=noise, two=dict(rms=best2[0], Ds=best2[1], Df=best2[2], a=best2[3].tolist()),
                        single=dict(rms=best1[0], alpha=float(best1[1]), K=float(best1[2]), A=best1[3]), dBIC=dbic)
    RESULT['D12'] = out
