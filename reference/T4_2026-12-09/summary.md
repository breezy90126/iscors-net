| | test | measured | result |
|---|---|---|---|
| A0 | positive control reproduces the two-peak signature | 7/12 | **PASS** |
| A1 | fbm: cannot mimic the two-peak CONTIN signature | matched 0/12, scan max 0% | **PASS** |
| A2 | confined: cannot mimic the two-peak CONTIN signature | matched 11/12, scan max 100% | **FAIL (can mimic)** |
| A3 | exchange: cannot mimic the two-peak CONTIN signature | matched 9/12, scan max 100% | **FAIL (can mimic)** |
| B0 | q test separates the models on synthetic movies | twopop: PASS/PASS; fbm: FAIL/FAIL; confined: FAIL/FAIL; exchange: FAIL/FAIL | **PASS** |
| Q1 | slow rate ~ q^2 | nu_slow = 0.50 ± 0.42 | **FAIL** |
| Q2 | fast rate ~ q^2 | nu_fast = 0.74 ± 0.28 | **FAIL** |
| Q3 | f_fast independent of q | +0.055 ± 0.058 /dec q^2 | **PASS** |
| Q4 | joint 4-band fit: alternatives dBIC > +10 | fbm +294, confined +59, exchange +57, brown +1304 | **PASS** |
| Q | OVERALL two populations (q test, real movie) |  | **FAIL** |
| C | whole nucleus model comparison, RECON_TAUS (D9 lags) | fbm +0, confined +0, exchange +23, brown +223 | **INCONCLUSIVE** |
| C | whole nucleus model comparison, TAUS (to 1024) | fbm -2, confined +2, exchange +3, brown +316 | **INCONCLUSIVE** |

**Real-movie per-band two-population fits**

| band | q_eff [1/um] | D_slow [um^2/s] | D_fast [um^2/s] | f_fast | rms/noise |
|---|---|---|---|---|---|
| q5.5 | 5.80 | 0.506 (±0.08 dec) | 9.49 (±0.05 dec) | 0.34 ± 0.02 | 2.47 |
| q7.5 | 7.64 | 0.512 (±0.04 dec) | 8.57 (±0.03 dec) | 0.31 ± 0.01 | 2.21 |
| q9.5 | 9.48 | 0.328 (±0.05 dec) | 6.1 (±0.04 dec) | 0.34 ± 0.01 | 3.12 |
| q11.5 | 11.53 | 0.23 (±0.05 dec) | 4.32 (±0.04 dec) | 0.36 ± 0.02 | 3.80 |

**Joint 4-band fits (real movie)**

| model | dBIC vs two pops | rms/noise per band | parameters |
|---|---|---|---|
| twopop | +0.0 | 3.91, 3.78, 3.46, 5.07 | two pops D_s=0.278, D_f=5.88 um2/s, f_fast=0.34 |
| exchange | +57.3 | 7.02, 4.74, 3.36, 7.21 | exchange D_free=6.14, D_bound=0.0001 um2/s, k_on=55.3, k_off=37 1/s (bound 0.60, residence 27 ms) |
| confined | +58.9 | 5.19, 5.35, 6.03, 6.71 | confined sigma=63 nm, D_cage=1.15, D_escape=0.0898 um2/s (cage time 3.39 ms) |
| fbm | +293.6 | 9.06, 11.90, 10.06, 9.70 | fBm alpha=0.577, K=0.0989 um2 s^-a (D*(1ms)=1.84, D*(5ms)=0.931) |
| brown | +1304.0 | 13.24, 18.01, 21.31, 25.76 | Brownian D=1.11 |

noise inflation applied before dBIC: 18.90 (B), RECON_TAUS (D9 lags): 8.04, TAUS (to 1024): 7.93 (C)