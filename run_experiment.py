"""Run a helium-3 example or an optional workflow from the full archive."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent


def demo():
    from src.seed_refit_all import do_mm, fit_wls, make_u

    data = ROOT / "dataset" / "He3_B.csv"
    temperature, values, uncertainty = np.loadtxt(data, delimiter=",", skiprows=1).T
    x, _, _ = make_u("ln", temperature, temperature.min(), temperature.max())
    p, q = 16, 16
    np.random.seed(42)
    initial, wls_error = fit_wls(x, values, uncertainty, p, q)
    if initial is None:
        raise RuntimeError("No weighted least-squares fit converged.")
    theta, mm_error = do_mm(initial, x, values, uncertainty, p + 1)
    print(f"He3_B, P={p}, Q={q}, seed=42")
    print("Maximum absolute normalized residual at the reference temperatures")
    print(f"WLS = {wls_error:.8g}, minimax = {mm_error:.8g}")
    output = ROOT / "runs"
    output.mkdir(exist_ok=True)
    np.savetxt(output / "He3_B_theta.txt", theta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["demo", "six", "neon", "eight"], nargs="?", default="demo")
    args = parser.parse_args()
    if args.case == "demo":
        demo()
        return

    if not (ROOT / "archive").is_dir():
        parser.error("This workflow needs the full study archive. Use demo for He3_B.")
    out = ROOT / "runs"
    out.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=args.case + "_", dir=out))
    print("Working copy", work, flush=True)
    shutil.copytree(ROOT / "archive", work, dirs_exist_ok=True)

    def run(*cmd):
        subprocess.run(
            [sys.executable, "-X", "utf8", *cmd], cwd=work, check=True,
            env={**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"},
        )

    if args.case == 'six':
        for folder in ('2026-12-02/strict_point30','2026-12-07/single_rational_refit'):
            run('results/'+folder+'/verify.py')
    if args.case == 'neon':
        os.environ.update(MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        run('results/2026-10-20_source_gap_audit/run_stable_extension.py')
        run('results/2026-10-25_neon_Beps/run_fit.py')
        run('results/2026-10-29_neon_correction_baselines/run.py')
    if args.case == 'eight':
        run('results/2026-12-09_eight_residual_comparisons/build.py')


if __name__ == "__main__":
    main()
