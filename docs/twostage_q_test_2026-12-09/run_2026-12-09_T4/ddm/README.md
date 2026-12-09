# DDM check (real movie, T4 run 2026-12-09)

Crop 142x142 px (11.9 um), 13 |q| rings 3.5-13 rad/um, per-ring two-population fit (no iPSF kernel).

- Measured spatial spectrum matches the scalar iPSF x preprocessing kernel: band q_eff within 0.2 rad/um.
- Ring fits are good: rms/noise 0.5-1.7.
- Both decay rates are nearly q-independent for q = 6-12.5 rad/um:
  Gamma_fast = 544 +- 50 /s (tau ~ 1.8 ms), Gamma_slow = 28 +- 3.5 /s (tau ~ 35 ms).
  nu_fast = 0.33 +- 0.14, nu_slow = 0.28 +- 0.26 (q^2 excluded).
  Gamma_slow drops to ~13 /s below q ~ 5.5 (larger errors).
- f_fast rises with q: 0.23 (q~5) -> 0.36 (q~11-13), slope 0.38 +- 0.06 per decade of q.
- Per-ring D values agree with the four iPSF-band fits within ~20 %, so the q-dependence is not a kernel artefact.

Reading: the "D_fast ~5, D_slow ~0.26 um^2/s" numbers are rates divided by q_eff^2 at q ~ 9.6, not diffusion
coefficients. The data show two relaxation times (~2 ms, ~35 ms) that do not scale like lateral diffusion
over 1/q = 0.08-0.17 um, with a fast amplitude that grows with q (local / in-place relaxation).
