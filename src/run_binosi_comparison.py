"""
P0-2b: Binosi et al. (2024/2025) power-law correlation quantitative comparison.
Equation: F(T) = sum_{k=1..n} a_k / (T/T0)^{b_k}
Valid for 2 K <= T <= 3000 K.
Uses H&G 2025 corrected b-parameters for He4 B(T).
"""
import numpy as np
import json, os, glob

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')

# Binosi equation parameters (Table IX, Binosi et al. 2024 JCP 160, 244305)
# b-parameters for He4 B use corrected values from H&G 2025 Metrologia
T0 = 100.0  # K, common for all

BINOSI_PARAMS = {
    'He4_B': {
        'n': 6,
        'a': [-2.313629e-7, -2.600944e-1, -5.991829, -3.191519e2, 6.694613e2, -3.323825e2],
        'b': [4.327481, 1.406369, 0.8015647, 0.3014178, 0.2604875, 0.2259761],  # H&G 2025 corrected
        'csv': os.path.join(DATA_ROOT, 'He4', 'density', 'second_density', 'verified', 'He4_B.csv'),
        'units': 'cm3/mol',
    },
    'He3_B': {
        'n': 6,
        'a': [-4.753277e-10, 1.976692e-8, -1.743840e-1, -1.431270e1, 6.478292e1, -3.825692e1],
        'b': [6.0, 5.162791, 1.363636, 0.641026, 0.2, 0.135135],
        'csv': os.path.join(DATA_ROOT, 'He3_B.csv'),
        'units': 'cm3/mol',
    },
    'He4_C': {
        'n': 8,
        'a': [-8.677343e-9, -1.772954e1, 1.501863e2, -5.865689e2, 1.086422e3, -1.671338e3, 1.863898e3, -6.600046e2],
        'b': [6.538462, 2.142857, 1.823529, 1.526316, 1.277778, 0.923077, 0.642857, 0.5],
        'csv': os.path.join(DATA_ROOT, 'He4', 'density', 'third_density', 'He4_C.csv'),
        'units': 'cm6/mol2',
    },
    'He3_C': {
        'n': 6,
        'a': [-7.844580e-4, -3.968348e2, 1.242512e3, -2.009221e3, 2.054704e3, -7.205123e2],
        'b': [3.740741, 1.272720, 1.142857, 0.9, 0.64, 0.5],
        'csv': os.path.join(DATA_ROOT, 'He3', 'density', 'third_density', 'He3_C.csv'),
        'units': 'cm6/mol2',
    },
}


def binosi_eval(T, params):
    """Evaluate Binosi power-law correlation at temperature(s) T."""
    n = params['n']
    a = params['a']
    b = params['b']
    T = np.atleast_1d(np.asarray(T, float))
    result = np.zeros_like(T)
    for k in range(n):
        result += a[k] / (T / T0) ** b[k]
    return result


def load_csv(fpath):
    data = np.genfromtxt(fpath, delimiter=',', skip_header=1, encoding='utf-8-sig')
    data = data[~np.isnan(data[:, 0])]
    return data[:, 0], data[:, 1], data[:, 2]


def load_mm_result(mm_dname):
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    sf = os.path.join(lit_dir, mm_dname, 'summary.json')
    if not os.path.exists(sf):
        return None
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    return s['best']['mm_max_err_u']


def main():
    print("=" * 90)
    print("Binosi et al. (2024) Power-Law Correlation vs Reference Data")
    print("Equation: F(T) = sum_k a_k / (T/100)^{b_k}")
    print("Valid range: 2 K <= T <= 3000 K")
    print("=" * 90)
    print()

    all_results = []

    for key, params in BINOSI_PARAMS.items():
        print(f"--- {key} ---")

        T_ref, Y_ref, u_ref = load_csv(params['csv'])

        # Filter to valid T range (2-3000 K)
        mask = (T_ref >= 2.0) & (T_ref <= 3000.0)
        T_use = T_ref[mask]
        Y_use = Y_ref[mask]
        u_use = u_ref[mask]
        n_excluded = len(T_ref) - len(T_use)

        print(f"  Reference data: {len(T_ref)} total, {len(T_use)} in valid range [2, 3000] K")
        if n_excluded > 0:
            print(f"  Excluded {n_excluded} points below 2 K")

        # Evaluate Binosi equation
        Y_binosi = binosi_eval(T_use, params)
        residuals = np.abs(Y_binosi - Y_use) / u_use
        emax = np.max(residuals)
        erms = np.sqrt(np.mean(residuals ** 2))
        worst_idx = np.argmax(residuals)

        print(f"  Binosi correlation: max|err/u| = {emax:.4f}, rms|err/u| = {erms:.4f}")
        print(f"  Worst residual at T = {T_use[worst_idx]:.2f} K: |err/u| = {residuals[worst_idx]:.4f}")

        # Load our MM result
        mm_map = {
            'He4_B': 'He4_He4_B', 'He3_B': 'He3_He3_B',
            'He4_C': 'He4_He4_C', 'He3_C': 'He3_He3_C',
        }
        mm_emax = load_mm_result(mm_map[key])
        if mm_emax:
            print(f"  Our MM:              max|err/u| = {mm_emax:.4f}")
            print(f"  MM improvement: {emax/mm_emax:.1f}x")
        print()

        all_results.append({
            'dataset': key,
            'N_valid': len(T_use),
            'N_total': len(T_ref),
            'binosi_emax': float(emax),
            'binosi_erms': float(erms),
            'mm_emax': float(mm_emax) if mm_emax else None,
        })

    # ---- Comparison table ----
    print("=" * 80)
    print("COMPARISON: Binosi Power-Law vs Our MM (Chebyshev Rational)")
    print("=" * 80)
    print(f"{'Dataset':<12} {'N':>4}  {'Binosi |r|max':>14}  {'MM |r|max':>12}  {'MM/Binosi':>10}")
    print("-" * 70)
    for r in all_results:
        mm_str = f"{r['mm_emax']:.4f}" if r['mm_emax'] else "N/A"
        ratio = f"{r['binosi_emax']/r['mm_emax']:.1f}x" if r['mm_emax'] and r['mm_emax'] > 0 else "---"
        print(f"{r['dataset']:<12} {r['N_valid']:>4}  {r['binosi_emax']:>14.4f}  {mm_str:>12}  {ratio:>10}")

    # ---- Save ----
    out_dir = os.path.join(BASE, 'results', 'binosi_comparison')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'binosi_comparison.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_dir}/binosi_comparison.json")


if __name__ == '__main__':
    main()
