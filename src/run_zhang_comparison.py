"""
Run Zhang et al. (2025) power-law equations for He-4 B, C, D.
Equation (12): Y(T)/[Y] = sum_i a_i * (T/K)^b_i
Parameters from Table 2 of Zhang et al. 2025 Metrologia 62 055008.
"""
import numpy as np
import json, os, glob

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')

# Zhang et al. 2025 Table 2 parameters
# Equation: Y(T) = sum_i a_i * (T)^b_i  (T in K, Y in [Y] units)
# [Y] units: B in cm3/mol, C in cm6/mol2, D in cm9/mol3
ZHANG_PARAMS = {
    'He4_B': {
        'description': 'He-4 second density virial coefficient B(T)',
        'valid_T': (0.5, 1000.0),
        'units': 'cm3/mol',
        'n_terms': 11,
        'a': [-1.27096669e4, 6.37213934e4, -1.20910612e5, 1.03052115e5,
              -3.33430859e4, 4.08392980e2, -4.20425223e2, -3.49186097e2,
              7.57461415e1, -3.93077881e-1, 1.43500588e-3],
        'b': [-6.25, -6.0, -5.75, -5.5, -5.25, -2.5, -2.0, -0.75, -0.25, 0.25, 0.75],
    },
    'He4_C': {
        'description': 'He-4 third density virial coefficient C(T)',
        'valid_T': (0.5, 3000.0),
        'units': 'cm6/mol2',
        'n_terms': 11,
        'a': [3.288773e6, -1.051565e7, 9.498349e6, -2.333341e6,
              -5.747775e4, -1.104962e4, 3.778635e4, -1.528505e4,
              8.672185e3, -8.956832e2, 2.775174e1],
        'b': [-8.75, -8.5, -8.25, -7.75, -2.75, -2.0, -1.5, -0.75, -0.5, -0.25, 0.0],
    },
    'He4_D': {
        'description': 'He-4 fourth density virial coefficient D(T)',
        'valid_T': (2.6, 2000.0),
        'units': 'cm9/mol3',
        'n_terms': 9,
        'a': [-5.617018e10, 4.737802e10, -2.140388e8, 7.882609e6,
              -5.856457e5, 9.803476e4, 2.400630e4, -4.129452e3, 1.903792e1],
        'b': [-10.0, -9.75, -5.75, -3.0, -1.5, -1.0, -0.5, -0.25, 0.25],
    },
}


def zhang_eval(T, params):
    """Evaluate Zhang et al. power-law equation at temperature(s) T."""
    T = np.atleast_1d(np.asarray(T, float))
    a = np.array(params['a'])
    b = np.array(params['b'])
    result = np.zeros_like(T)
    for ai, bi in zip(a, b):
        result += ai * (T ** bi)
    return result


def load_csv(fpath):
    """Load reference data CSV. Returns T, Y, u."""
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


def load_mm_result(gas_key):
    """Load our MM result for comparison."""
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    mm_map = {
        'He4_B': 'He4_He4_B',
        'He4_C': 'He4_He4_C',
        'He4_D': 'He4_He4_D',
    }
    sf = os.path.join(lit_dir, mm_map[gas_key], 'summary.json')
    if not os.path.exists(sf):
        return None
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    return s['best']['mm_max_err_u']


def find_csv(gas_key):
    """Find reference CSV file for comparison."""
    csv_map = {
        'He4_B': os.path.join(DATA_ROOT, 'He4', 'density', 'second_density', 'verified', 'He4_B.csv'),
        'He4_C': os.path.join(DATA_ROOT, 'He4', 'density', 'third_density', 'He4_C.csv'),
        'He4_D': os.path.join(DATA_ROOT, 'He4', 'density', 'fourth_density', 'He4_D.csv'),
    }
    fpath = csv_map.get(gas_key, '')
    if os.path.exists(fpath):
        return fpath
    # Try glob
    matches = glob.glob(os.path.join(DATA_ROOT, '**', os.path.basename(fpath)), recursive=True)
    return matches[0] if matches else None


def main():
    print("=" * 90)
    print("Zhang et al. (2025) Power-Law Equation Comparison")
    print("Equation (12): Y(T) = sum_i a_i * (T/K)^b_i")
    print("=" * 90)
    print()

    all_results = []

    for key in ['He4_B', 'He4_C', 'He4_D']:
        params = ZHANG_PARAMS[key]
        print(f"--- {key}: {params['description']} ---")
        print(f"    Valid T: {params['valid_T']} K, {params['n_terms']} terms")

        # Load reference data
        fpath = find_csv(key)
        if fpath is None:
            print(f"    ERROR: Reference data not found for {key}")
            continue
        T_ref, Y_ref, u_ref = load_csv(fpath)
        print(f"    Reference data: {len(T_ref)} points, T=[{T_ref[0]:.1f}, {T_ref[-1]:.1f}] K")

        # Filter to valid range
        T_min, T_max = params['valid_T']
        mask = (T_ref >= T_min) & (T_ref <= T_max)
        T_use = T_ref[mask]
        Y_use = Y_ref[mask]
        u_use = u_ref[mask]
        n_excluded = len(T_ref) - len(T_use)
        if n_excluded > 0:
            print(f"    Excluded {n_excluded} points outside valid range [{T_min}, {T_max}] K")

        # Evaluate Zhang equation
        Y_zhang = zhang_eval(T_use, params)
        residuals = np.abs(Y_zhang - Y_use) / u_use
        emax = np.max(residuals)
        erms = np.sqrt(np.mean(residuals ** 2))
        worst_idx = np.argmax(residuals)

        print(f"    Zhang eq: max|err/u| = {emax:.4f}, rms|err/u| = {erms:.4f}")
        print(f"    Worst residual at T = {T_use[worst_idx]:.2f} K: |err/u| = {residuals[worst_idx]:.4f}")

        # Residual distribution
        within_1 = np.sum(residuals < 1.0)
        within_13 = np.sum(residuals < 1/3)
        within_16 = np.sum(residuals < 1/6)
        print(f"    Points with |err/u| < 1:   {within_1}/{len(T_use)} ({100*within_1/len(T_use):.1f}%)")
        print(f"    Points with |err/u| < 1/3: {within_13}/{len(T_use)} ({100*within_13/len(T_use):.1f}%)")
        print(f"    Points with |err/u| < 1/6: {within_16}/{len(T_use)} ({100*within_16/len(T_use):.1f}%)")

        # Load our MM result
        mm_emax = load_mm_result(key)
        if mm_emax:
            print(f"    Our MM: max|err/u| = {mm_emax:.4f}")
            print(f"    Zhang/MM improvement: {emax/mm_emax:.1f}x")
        print()

        all_results.append({
            'dataset': key,
            'N_valid': int(len(T_use)),
            'N_total': int(len(T_ref)),
            'T_range': [float(T_use[0]), float(T_use[-1])],
            'zhang_emax': float(emax),
            'zhang_erms': float(erms),
            'mm_emax': float(mm_emax) if mm_emax else None,
            'zhang_n_terms': params['n_terms'],
        })

    # ---- Summary table ----
    print("=" * 80)
    print("COMPARISON: Zhang (2025) Power-Law vs Our MM (Chebyshev Rational)")
    print("=" * 80)
    header = f"{'Dataset':<12} {'N':>4}  {'Zhang |r|max':>14}  {'MM |r|max':>12}  {'Zhang/MM':>10}  {'Reported':>14}"
    print(header)
    print("-" * 80)
    for r in all_results:
        mm_str = f"{r['mm_emax']:.4f}" if r['mm_emax'] else "N/A"
        ratio = f"{r['zhang_emax']/r['mm_emax']:.1f}x" if r['mm_emax'] and r['mm_emax'] > 0 else "---"
        # Reported values for cross-validation
        reference_reported = {'He4_B': 0.59, 'He4_C': 1.77, 'He4_D': None}.get(r['dataset'], None)
        reference_str = f"{reference_reported:.4f}" if reference_reported else "---"
        print(f"{r['dataset']:<12} {r['N_valid']:>4}  {r['zhang_emax']:>14.4f}  {mm_str:>12}  {ratio:>10}  {reference_str:>14}")

    # ---- Save ----
    out_dir = os.path.join(BASE, 'results', 'zhang_comparison')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'zhang_comparison.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_dir}/zhang_comparison.json")


if __name__ == '__main__':
    main()
