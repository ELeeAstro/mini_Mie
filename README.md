# mini_Mie

mini_Mie is a set of test codes for fast integration of Mie theory over a particle size distribution, using Gaussian quadrature in place of a fine size grid. The aim is cheap, accurate cloud opacities for size distribution moment schemes such as [mini_cloud](https://github.com/ELeeAstro/mini_cloud).

The code is under active development, expect frequent bug fixes, improvements and updates.

## Methods

For each size distribution there is a numerical reference, integrated with the trapezoid rule on a log-spaced radius grid, and a quadrature version with 16 nodes:

| Directory | Size distribution, in radius | Parameters | Quadrature |
|---|---|---|---|
| `mini_Mie/lognormal` | log-normal | median radius `mu` [um], geometric width `sig` (sigma_g, not ln sigma_g) | Gauss-Hermite in ln r |
| `mini_Mie/exponential` | f(r) ~ exp(-r/beta) | mean radius `beta` [um] | Gauss-Laguerre in r/beta |
| `mini_Mie/gamma` | f(r) ~ r^(alpha-1) exp(-r/beta) | shape `alpha`, scale `beta` [um], mean radius alpha*beta | Gauss-Laguerre in r/beta, with x^(alpha-1) in the weights |

Each routine returns the extinction coefficient `b_ext` [cm-1], the single scattering albedo `ssa` and the asymmetry parameter `g` at one wavelength. The quadrature versions are about 300 times faster than the 10000-point reference and agree with it to about 0.1% in the demo case.

[AGENTS.md](AGENTS.md) is a guide for LLM coding agents, with the theory, numerics, coding style and known problems in one place.

## Requirements

- Python 3 with numpy (2.0 or later, for `np.trapezoid`), scipy, pandas, matplotlib
- [miepython](https://github.com/scottprahl/miepython) 3.x with numba, for the JIT compiled Mie efficiencies

## Running

From the repository root:

```
python mini_Mie/mini_Mie.py                 # one case per distribution, quadrature against numerical
python mini_Mie/test_1_ln_nk_RMSE.py        # log-normal sweep over mu and sig
python mini_Mie/test_2_exp_nk_RMSE.py       # exponential sweep over beta
python mini_Mie/test_3_gam_nk_RMSE.py       # gamma sweep over alpha and beta
```

The tests compute `b_ext` for SiO2 at 100 wavelengths from 0.3 to 30 um, using:

- a reference with 10000 radii from 1e-3 to 100 um
- a reduced numerical grid with 100 radii
- the 16-node quadrature

and report the RMSE and relative RMSE [%] of the reduced grid and the quadrature against the reference. Tables (`.csv`) and plots (`.png`, `.pdf`) are written to `mini_Mie/results/`, which is not tracked by git. The first call compiles the Mie routines with numba, so it is slower.

## Optical constants

`nk_data/` has the n,k tables of 62 condensates, the same as in gCMCRT, Exo_Skryer and mini_cloud (`nk_tables/`), with `.txt` in place of `[s].dat`. Each file has a 5 line header (number of lines and conductive flag, then the material and reference), followed by wavelength [um], n and k. `nk_data/plot_nk.py <file>` plots a table.

The tests read the tables with `np.loadtxt(..., skiprows=5)` and interpolate n and k linearly in wavelength, with k at least 1e-6.

## Citation

There is no paper for mini_Mie yet. If you use it, please cite miepython (Prahl) for the Mie efficiencies and the sources of the n,k data given in the header of each table.
