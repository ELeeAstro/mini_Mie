# AGENTS.md: guide to mini_Mie for LLMs

> It's clear modern science is changing in operation, therefore this md file has been generated to help LLMs operate and alter this code with human guidance. I (Elsie) asked Claude to write this md file to help agents with correct operation and expectations

Read this before running or changing the code. [README.md](README.md) covers running, the methods and the data. Where a document and the source disagree, the source is right: say so and fix the document.

## 1. What the code does

mini_Mie tests fast ways to integrate Mie efficiencies over a particle size distribution. Each distribution has a numerical reference (trapezoid rule on a radius grid) and a Gaussian quadrature version with 16 nodes. The goal is cloud opacity for moment schemes (mini_cloud) at a small number of Mie calls per wavelength.

| Path | Content |
|---|---|
| `mini_Mie/lognormal/int_ln_num_psd.py`, `int_ln_ana_psd.py` | log-normal: numerical, Gauss-Hermite |
| `mini_Mie/exponential/int_exp_num_psd.py`, `int_exp_ana_psd.py` | exponential: numerical, Gauss-Laguerre |
| `mini_Mie/gamma/int_gam_num_psd.py`, `int_gam_ana_psd.py` | gamma: numerical, Gauss-Laguerre |
| `mini_Mie/mini_Mie.py` | demo, one case per distribution with a fixed m = 4.0 - 0.1i at 0.5 um |
| `mini_Mie/test_1_ln_nk_RMSE.py`, `test_2_exp_nk_RMSE.py`, `test_3_gam_nk_RMSE.py` | error and timing sweeps with SiO2 n,k |
| `mini_Mie/results/` | output of the tests, not tracked by git |
| `nk_data/` | n,k tables, shared with gCMCRT, Exo_Skryer and mini_cloud |

"ana" in the file names means the quadrature version. It is not a closed form solution.

## 2. Run

```
python mini_Mie/mini_Mie.py
MPLBACKEND=Agg python mini_Mie/test_1_ln_nk_RMSE.py
```

- Every script calls `main()` at import, there is no `if __name__ == "__main__"`. Importing a script runs it.
- The scripts add the repository root to `sys.path`, so they can be run from anywhere. Output goes to `mini_Mie/results/` next to the script.
- `MIEPYTHON_USE_JIT=1` is set before miepython is imported. The first call compiles with numba (about 1-2 s). The tests cache it in `mini_Mie/.numba_cache`.
- The tests end with `plt.show()`, which blocks. Use `MPLBACKEND=Agg` when running without a display.
- One reference call (10000 radii) takes about 0.05 s, so the full sweeps are slow: about 100 wavelengths x 77 cases (test 1), 7 (test 2) and 42 (test 3) reference calls. Lower `n_lam` or the parameter lists for a quick check.
- Run one test at a time when timing.

## 3. Variables and units

Inputs are in um, internally converted to cm. Only the ratio of diameter to wavelength goes into miepython, so the log-normal routines pass both in cm and the others both in nm.

| Name | Meaning | Units |
|---|---|---|
| `r` | radius grid of the numerical routines | um |
| `N` | total number density | cm-3 |
| `lam` | wavelength | um |
| `m` | complex refractive index, n - ik (negative imaginary part, miepython convention) | |
| `mu`, `sig` | log-normal median radius, geometric standard deviation sigma_g | um, - |
| `beta` (exp) | mean radius | um |
| `alpha`, `beta` (gamma) | shape, scale. Mean radius alpha*beta | -, um |
| `b_ext` | extinction coefficient, sum of N Q_ext pi r^2 | cm-1 |
| `ssa`, `g` | single scattering albedo, asymmetry parameter | |
| `n_quad`, `x_quad`, `w_quad` | number of nodes, nodes and weights, module level | |

The distributions are in **radius**. mini_cloud uses distributions in particle **mass**: for the log-normal sigma_r = sigma_m^(1/3), and a gamma or exponential in mass is not a gamma or exponential with the same parameters in radius. Convert before comparing.

## 4. Theory

For a size distribution f(r) [cm-3 cm-1]:

```
b_ext = int Q_ext(r) pi r^2 f(r) dr
b_sca = int Q_sca(r) pi r^2 f(r) dr
ssa   = b_sca/b_ext
g     = int g(r) Q_sca(r) pi r^2 f(r) dr / b_sca
```

| Distribution | f(r) | Substitution | Sum |
|---|---|---|---|
| log-normal | N/(r sqrt(2 pi) ln sig) exp(-ln^2(r/mu)/(2 ln^2 sig)) | r = mu exp(sqrt(2) ln(sig) x) | N/sqrt(pi) sum w_i pi r_i^2 Q(r_i), Gauss-Hermite |
| exponential | N/beta exp(-r/beta) | r = beta x | N sum w_i pi r_i^2 Q(r_i), Gauss-Laguerre |
| gamma | N/(Gamma(alpha) beta^alpha) r^(alpha-1) exp(-r/beta) | r = beta x | N/Gamma(alpha) sum w_i x_i^(alpha-1) pi r_i^2 Q(r_i), Gauss-Laguerre |

- The quadrature integrates over 0 to infinity. The numerical reference only covers `r_min` to `r_max`.
- The Gauss-Hermite and Gauss-Laguerre weights match the log-normal and exponential exactly, so only the r^2 Q(r) part is approximated.
- For the gamma the x^(alpha-1) factor is put in the weights. The quadrature is exact only for integer alpha. Generalised Gauss-Laguerre (`scipy.special.roots_genlaguerre`) would include it in the weight function: this is an option, not a decision.
- Mie resonances (ripple structure) in Q(r) are smoothed out by a wide distribution, but not by a narrow one. Narrow distributions, e.g. sig = 1.01, are the hard case for both the reduced grid and the quadrature.

## 5. Numerics

| Item | Setting |
|---|---|
| Mie efficiencies | `miepython.efficiencies(m, d, lambda0)`, vectorised over d, JIT |
| Quadrature nodes | 16, computed at import, outside the timed region |
| Reference grid | 10000 log-spaced radii, 1e-3 to 100 um, trapezoid rule |
| Reduced grid | 100 log-spaced radii, same range |
| Wavelength grid (tests) | 100 log-spaced, 0.3 to 30 um |
| n,k interpolation | linear in wavelength, k at least 1e-6, error outside the table |
| Log-normal f(r) floor | 1e-199 |
| Error measures | RMSE and relative RMSE [%] of `b_ext` over the wavelengths, against the reference |

Rules:

1. **Keep the node computation outside the routines.** The timings compare Mie calls, not the cost of `hermgauss` or `laggauss`.
2. **Time only the integration call.** Keep `perf_counter` around the call itself.
3. **Keep the reference honest.** If a case is truncated by `r_min` or `r_max`, widen the grid rather than tune the quadrature to match it.
4. Report the number of Mie evaluations with the time, as the tests do.

## 6. Coding style

Follow the code that is already there.

- Python, two space indent, numpy vectorised over radius, no loops over radius.
- Short comments that label the next step, with units where useful:

```python
# Find number density per size (size distribution) [cm-3 cm-1], assuming exponential distribution - vectorised
f_r[:] = N/beta_cm * np.exp(-r_cm[:]/beta_cm)
```

- No banners, no docstrings with derivations, test results, dates or the history of a change.
- Leave the author's commented-out lines (titles, alternative labels) as they are.
- British spelling. No one-off helper routines or extra layers of abstraction.
- **Each script stands alone.** `load_nk_table`, `interpolate_m`, `rmse` and `relative_rmse_percent` are copied in each test. If one changes, make the same change in all three and keep them identical.
- One directory per distribution, with a `_num_psd` and an `_ana_psd` file and the same call signature pattern. Follow it for a new distribution.
- Do not add constants, fits or references from memory: ask, or give the reference.

## 7. How to change the code

1. Say what you plan to change and why, with the equation. **Changes to the method need approval from the user first.**
2. Make the same change in every distribution it applies to.
3. Run `mini_Mie.py` and the affected tests. Report what changed in numbers (relative RMSE, time, number of Mie calls), including what got worse.
4. Update `README.md` and this file if an interface, method or limit changed.
5. Commit only when asked. Do not push unless asked.

### n,k data

- `nk_data/` is a copy of `Exo_Skryer/nk_data` (identical to `gCMCRT/data/nk_tables` and `mini_cloud/nk_tables`, apart from the names). Do not edit a table here: change it at the source and copy it over, so the codes stay the same.
- The format is a 5 line header, then wavelength [um], n, k. Line 1 is the number of lines and a conductive flag, as read by the Fortran codes.

### Tests

| Check | Expect |
|---|---|
| `mini_Mie.py` | quadrature within about 0.1-0.3% of the reference for `b_ext`, `ssa` and `g` |
| Change meant to have no effect | identical output |
| New quadrature or node count | relative RMSE against the reference over the full sweep, and the time |

## 8. Known limits and open problems

Tell the user if their question depends on one of these.

| Where | Problem |
|---|---|
| Reference truncation | the 1e-3 to 100 um grid misses part of the cross-section of large distributions: log-normal mu = 10 um, sig = 2: 2.6%; exponential beta = 10 um: 0.3%; gamma alpha = 10, beta = 10 um (mean 100 um): 70%. The "error" of the quadrature in these corners is mostly error in the reference |
| Gamma, non-integer alpha | x^(alpha-1) is not a polynomial, so 16 Gauss-Laguerre nodes are not exact for it. Worst for small alpha (0.1 in test 3) |
| Narrow log-normal | at sig = 1.01 the 100-point grid samples ln r every 0.12 against a width of 0.01, so the reduced grid is not meaningful there |
| Tests | only `b_ext` is compared in the sweeps. `ssa` and `g` are only checked in `mini_Mie.py` |
| Compact spheres | homogeneous spheres only, no mixing rule for mixed grains |
| n,k | linear interpolation in wavelength, k floored at 1e-6 |

## 9. Working with the user

- The user is the scientist and makes the method decisions. Give a recommendation with the reason and the size of the effect.
- Separate what was measured in a run, what was derived, and what is a guess.
- Do not invent references, constants or test results. If a run failed or was not done, say so.
- Keep answers short and in plain language, with units.
