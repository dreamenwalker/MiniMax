# MiniMax

MiniMax fits temperature-dependent virial coefficients with a ratio of two Chebyshev series. The fit accounts for the standard uncertainty of each reference value. The included example uses the second density virial coefficient of helium-3 from 0.5 K to 1000 K.

## Helium-3 example

From the repository root, use Python 3.13 with NumPy and SciPy.

```bash
python -m pip install numpy==2.1.3 scipy==1.15.3
python run_experiment.py demo
```

The example reads [He3_B.csv](dataset/He3_B.csv) and reports the largest absolute normalized residual before and after minimax refinement. It saves the fitted coefficients in `runs/He3_B_theta.txt`. The first 17 entries are the numerator coefficients. The remaining 16 are the denominator coefficients of orders 1 through 16. The constant denominator coefficient is fixed at 1.

## Fitting method

For each reference temperature $T_i$, the code maps $\log T_i$ linearly to $[-1,1]$. Given a reference value $Y_i$ and standard uncertainty $u_i$, the objective for the rational approximation $R$ is

$$
E_{\max} = \max_i \left|\frac{R(x_i)-Y_i}{u_i}\right|.
$$

The example uses seed 42 and degrees $P=Q=16$. Each restart begins with a Huber loss and continues with weighted least squares. The candidate with the smallest maximum absolute normalized residual initializes a Nelder–Mead search. This local search evaluates the objective at the tabulated temperatures. It provides no guarantee of a global minimum or of accuracy between those temperatures.

## Research scripts

| Files | Purpose |
| --- | --- |
| [seed_refit_all.py](src/seed_refit_all.py) | Chebyshev evaluation, fitting routines and repeated fits with fixed seeds |
| [experiment_all_gases.py](src/experiment_all_gases.py), [experiment_transforms.py](src/experiment_transforms.py) | Batch fitting and comparison of temperature transformations |
| [cap_refit.py](src/cap_refit.py) | Degree selection with a limit on the number of parameters |
| `src/run_*.py`, `src/rebuild_baseline_25.py` | Baseline methods and comparisons with literature correlations |
| `src/gen_fig_su_comparison.py`, `src/render_paper_figures_vector.py` | Figures from reference data and saved results |
| [verify.py](verify.py) | Checks saved predictions and comparisons against the full study archive |

This release includes one [example dataset](dataset/README.md). The batch analyses, figure scripts, verification and the `six`, `neon` and `eight` workflows require additional inputs or archived results. The phase-shift calculations also require the external TAPPS software and its data. These resources are outside this release. [environment.txt](environment.txt) lists the Python package versions used for the broader study.
