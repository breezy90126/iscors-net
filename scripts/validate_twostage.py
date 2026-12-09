"""Local validation of utils/twostage.py (numpy only): unit checks + the q test on synthetic movies.

    python scripts/validate_twostage.py --N 128 --seeds 1 --out docs/twostage_q_test_2026-12-09
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import utils.ipsf_kernel as ik  # noqa: E402
import utils.twostage as ts  # noqa: E402

DT, PX, BIN, T, HP_W = 2e-4, 42e-9, 2, 5000, 1501
OPT = dict(cam_px_m=PX, bin_factor=BIN, wavelength=660e-9, NA=1.49, n_medium=1.38,
           z_list=[z * 1e-9 for z in (-300, -150, 0, 150, 300)], geometry='transmission')
TAUS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
BANDS = [('all', None, None), ('q5.5', 5.5, 1.0), ('q7.5', 7.5, 1.0), ('q9.5', 9.5, 1.0), ('q11.5', 11.5, 1.0)]
TWOPOP = dict(kind='twopop', Df=5.0, Ds=0.26, f=0.4)


def unit_checks():
    out = {}
    q2 = np.array([10., 80., 150.]); t = np.array([0, 1e-3, 1e-2, 0.1])
    m = dict(kind='exchange', Df=5, Db=0.05, kon=30, koff=20)
    F = ts.isf(q2, t, m); err = 0
    for j, q in enumerate(q2):
        M = np.array([[-5 * q - 30, 20], [30, -0.05 * q - 20]]); p = np.array([20, 30]) / 50
        w, V = np.linalg.eig(M)
        for i, tt in enumerate(t):
            E = (V @ np.diag(np.exp(w * tt)) @ np.linalg.inv(V)).real
            err = max(err, abs(np.ones(2) @ E @ p - F[i, j]))
    out['exchange ISF vs matrix exponential (max abs err)'] = float(err)
    stack = ik.scalar_ipsf_stack(OPT['z_list'], n_pix=256, pixel_size=PX, wavelength=660e-9, NA=1.49,
                                 n_medium=1.38, geometry='transmission')
    q2, S = ik.ipsf_spectrum(stack, PX, bin_factor=BIN, n_q2_bins=512)
    p = ts.Pipe(TAUS, 3500, DT, q2, S, hp_W=HP_W)
    e = max(float(np.abs(p.expected(dict(kind='brown', D=D)) -
                         ik.ipsf_kernel(TAUS, DT, q2, S, D=np.array([D * 1e-12]), T=3500, highpass_W=HP_W)[0][:, 0]).max())
            for D in (0.05, 0.26, 5.0, 50.0))
    out['Pipe.expected vs ik.ipsf_kernel (max abs err)'] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--N', type=int, default=128)
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--out', default='docs/twostage_q_test_2026-12-09')
    ap.add_argument('--models', default='twopop,fbm,confined,exchange')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    res = dict(unit=unit_checks())
    print(res['unit'])
    stack = ik.scalar_ipsf_stack(OPT['z_list'], n_pix=256, pixel_size=PX, wavelength=660e-9, NA=1.49,
                                 n_medium=1.38, geometry='transmission')
    q2x, Sx = ik.ipsf_spectrum(stack, PX, bin_factor=BIN)
    bs = ts.band_spectra(q2x, Sx, BANDS, 4.0, PX * BIN)
    Th = T - 2 * (HP_W // 2)
    pipes = {n: ts.Pipe(TAUS, Th, DT, q, s, hp_W=HP_W) for n, q, s in bs}
    # alternatives matched to the two-population ALL-band curve (+12% white, real-like noise)
    g_all = 0.88 * pipes['all'].expected(TWOPOP)
    models = {'twopop': TWOPOP}
    for k in ('fbm', 'confined', 'exchange'):
        f = ts.fit_model(k, [pipes['all']], [g_all], [np.full(len(TAUS), 2.3e-3)])
        models[k] = f['model']
        print(f'matched {k}: {f["text"]}  rms {f["rms_over_noise"][0]:.2f} x 0.0023')
    res['matched'] = {k: ts.describe(m) for k, m in models.items()}
    names = [b[0] for b in BANDS[1:]]
    res['cases'] = []
    for k in a.models.split(','):
        for seed in range(a.seeds):
            print(f'\n=== simulated {k} (seed {seed}, {a.N}x{a.N}) : {ts.describe(models[k])}')
            cv, info = ts.sim_band_case(models[k], a.N, T, DT, BANDS, TAUS, HP_W, q2x, Sx, OPT, seed=seed)
            r = ts.q_test(cv, [pipes[n] for n in names], names)
            res['cases'].append(dict(model=k, seed=seed, truth=ts.describe(models[k]), qs=r['qs'],
                                     verdict=r['verdict'], best=r['cmp']['best'],
                                     dBIC={kk: v['dBIC_vs_twopop'] for kk, v in r['cmp']['fits'].items()},
                                     rows=r['rows']))
            print(f'({time.time() - t0:.0f}s)')
    json.dump(res, open(os.path.join(a.out, f'validation_N{a.N}.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
