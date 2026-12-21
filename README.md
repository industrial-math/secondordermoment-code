# Code and data for "A second-order consistent relaxation system for the low-Mach limit of the BGK equation, with calibrated Maxwell walls"

This repository holds the symbolic checks, the BGK and relaxation solvers (periodic, Couette and two-dimensional channel), the half-space solvers and the result files behind the tables, figure and quoted checks of the preprint

> A. Klar, *A second-order consistent relaxation system for the low-Mach limit of the BGK equation, with calibrated Maxwell walls*, preprint, Zenodo, 2026. Community: [Industrial Mathematics Group](https://zenodo.org/communities/img).

- `derivation/`: sympy scripts for the moment equations, the corrected system, the relation to Navier–Stokes–Fourier and the wall conditions.
- `numerics/`: solvers, run scripts and their result files (`.json`, `.txt`, cached BGK references `.npz`); `numerics/kinlib/` has the half-space and channel solvers.
- `wall2d.pdf`: the figure of the two-dimensional channel, made by `numerics/fig_wall2d.py`.

The code was written with substantial assistance from the generative AI system Claude (Anthropic); see the section "Use of AI tools" of the preprint for how the results were checked.

## Which file backs which result

Run all scripts from `numerics/`, the symbolic scripts from `derivation/`. Python 3 with numpy, scipy, matplotlib and sympy. Section, table and figure numbers refer to the preprint.

| Paper item | Script | Result file(s) |
|---|---|---|
| Half-space coefficients and fits (table of coefficients) | `kinlib/milne.py`, `kinlib/creep.py`, `kinlib/strainjump.py` | printed by the scripts |
| 1D periodic, nonlinear part, A = 1, gradient form (quoted in the text) | `study1d.py 1.0` | `study1d_amp1.0_v2.json`, `study1d_v2_amp1.txt` |
| 1D periodic, nonlinear part, A = 1: (3.2) and (2.5) columns of Table 2, shear-flow columns of Table 4 (incomplete versions) | `study1d_alg.py` | `study1d_amp1.0_alg.json`, `study1d_alg.txt` |
| 1D periodic, total error, A = 3 (Table 2, right) | `study1d.py 3.0` | `study1d_amp3.0_v2.json`, `study1d_v2_amp3.txt` |
| 1D periodic with background flow | `study1d.py 1.0 1.0`; `archive_checks.py cubic` | `study1d_amp1.0_U1.0_v2.json`; `check_cubic.json` |
| 1D resolution checks | `conv_check1d.py`; `nv_check1d.py` | `conv_check1d.json`; `nv_check1d.json` |
| 2D periodic (Taylor–Green; Table 3, Taylor–Green columns of Table 4) | `nl2d.py 1.0`, `nl2d.py 2.0`; `archive_checks.py res2d` | `nl2d_A1.0.json`, `nl2d_A2.0.json`, `nl2d_A*.txt`; `check_res2d.json` |
| Couette (Table 7: cal, lin, old, uncal) | `nlwall.py I II U T` | `couette_{I,II,U,T}.json`, `couette_v3.txt`; cached BGK references `couette_kin_*.npz` |
| Couette reference accuracy; cal errors of Table 7 for eps <= 0.02 (`err_cal_ref12`) | `couette_refcheck.py` | `couette_refcheck.json` |
| 2D channel, BGK references | `wall2d_kin_study2.py eps 2`, `wall2d_kin_level.py 0.005 2` | `wall2d_kinL{0,1,2}_{eps}.json` |
| 2D channel, relaxation solutions | `wall2d_relax_study.py`, `wall2d_relax_oldnl.py` | `wall2d_relax_{eps}.json`, `wall2d_relax256_{eps}.json` |
| 2D channel, Table 8, orders, Figure 1 | `wall2d_compare2.py`, `tab_wall2d.py`, `fig_wall2d.py` | `wall2d_errors2.json`, `nsf2d.json`, `wall2d.pdf` (top level) |
| 2D channel, NSF with kinetic slip (table columns, variants in the findings) | `nsf2d.py` | `nsf2d.json`, `nsf2d.txt` |
| 2D channel, wall data split into velocity and temperature parts (Table 9) and stresses/heat fluxes (Table 10): BGK (levels 0, 1, with fluxes), calibrated system and NSF | `wall2d_split.py CASE EPS` (CASE = base, U, T; eps = 0.02, 0.01, 0.005), `wall2d_split_eval.py`, `tab_split.py` | `wall2d_split_{CASE}_{eps}.json`, `wall2d_split.txt`, `wall2d_split_summary.json` |
| 2D channel, cause of the first-order pointwise wall stress and heat flux (Knudsen-layer jump, section on the 2D channel and Table 10) | `wall2d_layer.py CASE EPS` (CASE = U, T: eps = 0.02, 0.01, 0.005; base: eps = 0.01, 0.005; BGK level 0), `wall2d_layer_eval.py` | `wall2d_layer_{CASE}_{eps}.npz`, `wall2d_layer.txt` |
| Knudsen-layer jump of the wall fluxes: coefficients A_T, A_s, B_u, B_K (Section 6, eq. layerjump) | `kinlib/layerflux.py` | printed |
| 2D channel, wall fluxes of cal with the layer jump added (Table 10, column cal + jump; text) | `wall2d_wallcorr.py` (uses `wall2d_layer_*.npz`) | `wall2d_wallcorr.txt` |
| Couette, wall shear stress and wall heat flux of cal against BGK (Section 7.4, item wall fluxes) | `couette_flux.py` | `couette_flux.txt` |
| Comparison with NSF, cost: steady relaxation solver by Newton-Krylov; cost against NSF | `relax2d_nk.py`, `timing2d_nk.py 0.01` | `timing2d_nk_0.01.txt` |
| Comparison with NSF: error against cost, 1D periodic, same ETDRK4 scheme for cal and NSF | `cost1d.py` | `cost1d.txt` |
| Comparison with NSF: wall data on the kinetic time scale (linear time-harmonic channel, BGK / cal / linearized NSF) | `unsteady_wall.py` (`kinlib/channel_harmonic.py`) | `unsteady_wall.txt` |
| Comparison with NSF: wall fluxes of NSF with the Knudsen-layer jump added | `wall2d_wallcorr_nsf.py` | `wall2d_wallcorr_nsf.txt` |
| Comparison with NSF: error ratio NSF / cal against the mix of velocity and temperature data (linear, exact; 2D by superposition) | `mix_linear.py`, `wall2d_mix.py` | `mix_linear.txt`, `wall2d_mix.txt` |
| Comparison with NSF: direct 2D runs with other wall data (reversed velocity data, wavenumber 2) | `wall2d_scan.py CASE EPS` (flip: eps = 0.01, 0.005; k2: eps = 0.01; about 1.5 h each), `wall2d_scan_eval.py` | `wall2d_scan_{flip,k2}_{eps}.json`, `wall2d_scan.txt` |
| 2D BGK solver checks | `guess_check2d.py`; `archive_checks.py modesolver`; `kin2d_conv.py 0.02` | `check_guess2d.json`; `check_modesolver.json`; `kin2d_conv_002.txt` |
| Linear channel (Table 11; time-harmonic values quoted in the text) | `channel_new.py 1.0`, `channel_new.py 0.5` | `channel_new_chi1.txt`, `channel_new_chi05.txt` |
| Original system in the linear channel; BGK refinement | `channel_old.py` | `channel_old.json` |
| Check of the second-order theorem (Table 12) | `second_order_new.py` | `second_order_new.txt` |
| Periodic test, NSF column (Table 2) | `nsf_study1d.py 1.0` (NSF solver `nsf1d.py`) | `nsf_study1d_amp1.0.json`, `nsf_study1d_amp1.txt` |
| Fluxes and initial layer (Section 7.3, Tables 5 and 6) | `nsf_flux1d.py 1.0` | `nsf_flux1d_A1.0.json`, `nsf_flux1d_A1.txt` |
| Couette, NSF with kinetic slip, d = 2 (Table 7) and d = 3 (text) | `nsf_couette.py` | `nsf_couette.json`, `nsf_couette.txt` |
| Couette with velocity dimension d = 3 (values quoted in Section 7.4) | `nlwall3d.py I II` | `couette3d_{I,II}.json`, `couette3d_{I,II}.txt`; cached BGK references `couette3d_kin_*.npz` |
| 2D channel, solver cost | `timing2d.py 0.01` | `timing2d_0.01.json`, `timing2d_0.01.txt` |
| Relation to NSF (Proposition 3.6), d = 2 | `derivation/nsf_vs_bgk.py` | printed (zero matrices) |
| Relation to NSF (Proposition 3.6), d = 2 and 3 | `derivation/nsf_vs_bgk_d.py` | `derivation/nsf_vs_bgk_d.txt` |
| Symbolic checks | `derivation/grad13_lowmach.py [3]`, `eqmoments.py [3]`, `coupled3d.py`, `layer13.py` (d = 2), `bform.py`, `kernel_bc.py`, `grad_jump.py` | printed |

The two-dimensional relaxation solver `relax2d_wall.py` marches to steady state with an asymptotic-preserving IMEX scheme.

## Runtimes (2 cores, 8 GB)
Most scripts: seconds to minutes (`nsf2d.py`: 6 min). `couette_refcheck.py`: 45 min. `wall2d_split.py`: 1 to 1.5 h per case and eps (one core). `wall2d_layer.py`: 12 to 14 min per case and eps (longer when run beside other jobs). `couette_flux.py`: about 10 min. `nsf_vs_bgk_d.py`: 30 s. 2D BGK references: 10–25 min per level, 75 min and 3.5 GB for level 2 at eps = 0.005; do not run two of them at once.

## Licence

MIT, see `LICENSE`. Please cite the preprint and this archive (see `CITATION.cff`).
