"""
Run cubic spline interpolation comparison on virial coefficient data.
This is the de facto standard interpolation method in metrology practice.
We evaluate interpolation error using leave-one-out-style cross-validation:
build spline on all-but-one points, evaluate at held-out point.
"""
import numpy as np
from scipy.interpolate import CubicSpline
import json, os, glob, sys

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')

# Representative datasets for comparison
DATASETS = [
    # (key, csv_path, description)
    ('He3_B', os.path.join(DATA_ROOT, 'He3_B.csv'),
     'He-3 B (2nd density)'),
    ('He4_B', os.path.join(DATA_ROOT, 'He4', 'density', 'second_density', 'verified', 'He4_B.csv'),
     'He-4 B (2nd density)'),
    ('He3_C', os.path.join(DATA_ROOT, 'He3', 'density', 'third_density', 'He3_C.csv'),
     'He-3 C (3rd density)'),
    ('He4_C', os.path.join(DATA_ROOT, 'He4', 'density', 'third_density', 'He4_C.csv'),
     'He-4 C (3rd density)'),
    ('Ar_B', os.path.join(DATA_ROOT, 'Ar', 'density', 'second_density', 'Ar_B.csv'),
     'Ar B (2nd density)'),
    ('Ne_B', os.path.join(DATA_ROOT, 'Ne', 'density', 'second_density', 'Ne_B.csv'),
     'Ne B (2nd density)'),
]


def load_csv(fpath):
    data = None
    for enc in ['utf-8-sig', 'utf-8', 'gbk', 'latin-1']:
        try:
            data = np.genfromtxt(fpath, delimiter=',', skip_header=1, encoding=enc)
            if len(data) > 0 and not np.all(np.isnan(data[:, 0])):
                break
        except Exception:
            continue
    if data is None or len(data) == 0:
        raise ValueError(f"Could not load {fpath}")
    data = data[~np.isnan(data[:, 0])]
    return data[:, 0], data[:, 1], data[:, 2]


def load_mm_emax(mm_dname):
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    sf = os.path.join(lit_dir, mm_dname, 'summary.json')
    if not os.path.exists(sf):
        return None
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    return s['best']['mm_max_err_u']


def evaluate_spline_cv(T, Y, u):
    """Cross-validate cubic spline: LOO interpolation error.
    For each point i, build spline on all OTHER points, evaluate at point i.
    Returns max|spline(T_i) - Y_i| / u_i.
    """
    N = len(T)
    residuals = np.zeros(N)

    for i in range(N):
        # Leave out point i
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        T_train, Y_train = T[mask], Y[mask]

        try:
            # Natural cubic spline
            cs = CubicSpline(T_train, Y_train, bc_type='natural', extrapolate=True)
            Y_pred = cs(T[i])
            residuals[i] = abs(Y_pred - Y[i]) / u[i]
        except Exception as e:
            residuals[i] = np.inf

    return np.max(residuals), np.sqrt(np.mean(residuals**2)), residuals


def evaluate_spline_midpoint(T, Y, u):
    """Evaluate spline at midpoints between adjacent data points.
    Uses ALL points for spline, evaluates at T_mid = (T_i + T_{i+1})/2.
    Compares against linear interpolation of reference values at midpoints.
    """
    N = len(T)

    # Build spline on all points
    cs = CubicSpline(T, Y, bc_type='natural', extrapolate=True)

    residuals = []
    for i in range(N - 1):
        T_mid = (T[i] + T[i+1]) / 2.0
        Y_spline = cs(T_mid)

        # Linear interpolation of reference at midpoint
        Y_ref_mid = Y[i] + (Y[i+1] - Y[i]) * (T_mid - T[i]) / (T[i+1] - T[i])
        u_mid = (u[i] + u[i+1]) / 2.0

        # Error: spline vs linear interpolation of reference
        residuals.append(abs(Y_spline - Y_ref_mid) / u_mid)

    residuals = np.array(residuals)
    return np.max(residuals), np.sqrt(np.mean(residuals**2)), residuals


def main():
    print("=" * 90)
    print("CUBIC SPLINE INTERPOLATION COMPARISON")
    print("De facto standard in metrology practice")
    print("=" * 90)
    print()

    all_results = []

    for key, csv_path, desc in DATASETS:
        if not os.path.exists(csv_path):
            # Try glob
            matches = glob.glob(os.path.join(DATA_ROOT, '**', os.path.basename(csv_path)), recursive=True)
            if matches:
                csv_path = matches[0]
            else:
                print(f"SKIP {desc}: data not found at {csv_path}")
                continue

        print(f"--- {desc} ---")
        T, Y, u = load_csv(csv_path)
        print(f"  Data: {len(T)} points, T=[{T[0]:.1f}, {T[-1]:.1f}] K")

        # Method 1: LOO cross-validation (most rigorous)
        emax_loo, erms_loo, resid_loo = evaluate_spline_cv(T, Y, u)
        print(f"  Spline LOO-CV:  max|err/u| = {emax_loo:.4f}, rms = {erms_loo:.4f}")

        # Method 2: Midpoint evaluation (H&G-style)
        emax_mid, erms_mid, resid_mid = evaluate_spline_midpoint(T, Y, u)
        print(f"  Spline midpoints: max|err/u| = {emax_mid:.4f}, rms = {erms_mid:.4f}")

        # Our MM result
        mm_map = {
            'He3_B': 'He3_He3_B', 'He4_B': 'He4_He4_B',
            'He3_C': 'He3_He3_C', 'He4_C': 'He4_He4_C',
            'Ar_B': 'Ar_argon_B_with_uncertainty',
            'Ne_B': 'Ne_natural',
        }
        mm_emax = load_mm_emax(mm_map[key])
        if mm_emax:
            print(f"  Our MM:         max|err/u| = {mm_emax:.4f}")
            print(f"  MM vs spline LOO: {emax_loo/mm_emax:.1f}x" if mm_emax > 0 else "")

        # Find worst points
        worst_idx_loo = np.argmax(resid_loo)
        print(f"  Worst LOO point: T={T[worst_idx_loo]:.1f} K, |err/u|={resid_loo[worst_idx_loo]:.1f}")
        print()

        all_results.append({
            'dataset': desc,
            'N': int(len(T)),
            'T_range': [float(T[0]), float(T[-1])],
            'spline_loo_emax': float(emax_loo),
            'spline_loo_erms': float(erms_loo),
            'spline_mid_emax': float(emax_mid),
            'spline_mid_erms': float(erms_mid),
            'mm_emax': float(mm_emax) if mm_emax else None,
        })

    # ---- Summary table ----
    print("=" * 100)
    print("COMPARISON: Cubic Spline Interpolation vs Our MM Chebyshev Rational")
    print("=" * 100)
    header = f"{'Dataset':<25} {'N':>4}  {'Spline LOO':>12}  {'Spline Mid':>12}  {'Our MM':>10}  {'MM/Spline':>10}"
    print(header)
    print("-" * 85)
    for r in all_results:
        mm_str = f"{r['mm_emax']:.4f}" if r['mm_emax'] else "N/A"
        ratio = f"{r['spline_loo_emax']/r['mm_emax']:.1f}x" if r['mm_emax'] and r['spline_loo_emax'] < 1e6 else "---"
        print(f"{r['dataset']:<25} {r['N']:>4}  {r['spline_loo_emax']:>12.4f}  {r['spline_mid_emax']:>12.4f}  {mm_str:>10}  {ratio:>10}")

    # Save
    out_dir = os.path.join(BASE, 'results', 'spline_comparison')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'spline_comparison.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_dir}/spline_comparison.json")


if __name__ == '__main__':
    main()
