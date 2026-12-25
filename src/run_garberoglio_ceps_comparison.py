"""
Run Garberoglio et al. (2024) Cε correlation comparison.
Equation (28): Cε(T) = sum_{i=0}^{7} a_i / (T/100)^{i/4}
Equation (29): U(Cε)(T) = A0 + A1/(T)^c1 + A2 * T^c2
Parameters from Table V of Garberoglio et al. 2024 JCP 161, 144111.
"""
import numpy as np
import json, os, glob

BASE = os.path.dirname(__file__) + '/..'

# Garberoglio et al. 2024 Table V parameters
# Equation: Cε(T) = sum_i a_i / (T/T0)^(i/4), T0 = 100 K
T0 = 100.0

GARBEROGLIO_CEPS_PARAMS = {
    'He4_Ceps': {
        'description': 'He-4 third dielectric virial coefficient',
        'a': [1.9033609, -15.323918, 35.127299, -40.557701,
              26.791791, -10.287595, 2.1396471, -0.18708452],
        'A0': 0.025, 'A1': 0.56, 'c1': 2.5, 'A2': 1.3e-5, 'c2': 1.0,
        'T_range': (1.0, 3000.0),
        'n_data': 59,
    },
    'He3_Ceps': {
        'description': 'He-3 third dielectric virial coefficient',
        'a': [1.3344520, -11.578528, 25.168552, -26.713005,
              15.880988, -5.3971592, 0.97873912, -0.073481209],
        'A0': 0.02, 'A1': 0.25, 'c1': 2.0, 'A2': 2e-4, 'c2': 2.0/3.0,
        'T_range': (1.0, 3000.0),
        'n_data': 56,
    },
}


def garberoglio_ceps(T, params):
    """Evaluate Garberoglio Cε correlation at temperature(s) T."""
    T = np.atleast_1d(np.asarray(T, float))
    a = np.array(params['a'])
    result = np.zeros_like(T)
    for i, ai in enumerate(a):
        result += ai / (T / T0) ** (i / 4.0)
    return result


def garberoglio_uceps(T, params):
    """Evaluate Garberoglio U(Cε) correlation at temperature(s) T."""
    T = np.atleast_1d(np.asarray(T, float))
    return params['A0'] + params['A1'] / (T ** params['c1']) + params['A2'] * (T ** params['c2'])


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


def load_mm_emax(mm_dname):
    """Load our MM result for comparison."""
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    sf = os.path.join(lit_dir, mm_dname, 'summary.json')
    if not os.path.exists(sf):
        return None
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    return s['best']['mm_max_err_u']


def find_csv(gas_key):
    """Find reference CSV file."""
    # Garberoglio 2024 Cε data is the reference - find from our results
    # Look in data directories
    data_globs = {
        'He4_Ceps': os.path.join(BASE, 'dataset', '**', '*4He*C*dielectric*', '*.csv'),
        'He3_Ceps': os.path.join(BASE, 'dataset', '**', '*3He*C*dielectric*', '*.csv'),
    }
    # Try to find by using the data file path from our results
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    mm_map = {
        'He4_Ceps': 'He4_He4_C_jiedian_k=1',
        'He3_Ceps': 'He3_He3_C_jiedian_k=1',
    }
    sf = os.path.join(lit_dir, mm_map[gas_key], 'summary.json')
    if os.path.exists(sf):
        with open(sf, 'r', encoding='utf-8', errors='replace') as f:
            s = json.load(f)
        data_file = s.get('file', '')
        # Try to find the actual file
        fpath = os.path.join(BASE, 'dataset', data_file)
        if os.path.exists(fpath):
            return fpath
        matches = glob.glob(os.path.join(BASE, 'dataset', '**', os.path.basename(data_file)), recursive=True)
        if matches:
            return matches[0]

    # Fallback: glob search
    matches = glob.glob(data_globs.get(gas_key, ''), recursive=True)
    return matches[0] if matches else None


def main():
    print("=" * 90)
    print("Garberoglio et al. (2024) Cε Correlation Comparison")
    print("Equation (28): Cε(T) = sum_i a_i / (T/100)^{i/4}")
    print("=" * 90)
    print()

    all_results = []

    for key in ['He4_Ceps', 'He3_Ceps']:
        params = GARBEROGLIO_CEPS_PARAMS[key]
        print(f"--- {key}: {params['description']} ---")
        print(f"    Valid T: {params['T_range']} K, 8-term expansion")
        print(f"    Reference: {params['n_data']} ab initio data points")

        # Load reference data
        fpath = find_csv(key)
        if fpath is None:
            print(f"    ERROR: Reference data not found for {key}")
            continue
        T_ref, Y_ref, u_ref = load_csv(fpath)
        print(f"    Loaded {len(T_ref)} points, T=[{T_ref[0]:.1f}, {T_ref[-1]:.1f}] K")

        # Evaluate Garberoglio correlation
        Y_gar = garberoglio_ceps(T_ref, params)
        residuals = np.abs(Y_gar - Y_ref) / u_ref
        emax = np.max(residuals)
        erms = np.sqrt(np.mean(residuals ** 2))
        worst_idx = np.argmax(residuals)

        print(f"    Garberoglio corr: max|err/u| = {emax:.4f}, rms|err/u| = {erms:.4f}")
        print(f"    Worst residual at T = {T_ref[worst_idx]:.2f} K: |err/u| = {residuals[worst_idx]:.4f}")

        # Also evaluate using their own uncertainty formula
        u_gar = garberoglio_uceps(T_ref, params)
        residuals_self = np.abs(Y_gar - Y_ref) / u_gar
        emax_self = np.max(residuals_self)
        print(f"    vs own U(Cε):    max|err/u_gar| = {emax_self:.4f}")

        # Distribution
        within_1 = np.sum(residuals < 1.0)
        within_13 = np.sum(residuals < 1/3)
        print(f"    Points with |err/u| < 1:   {within_1}/{len(T_ref)} ({100*within_1/len(T_ref):.1f}%)")
        print(f"    Points with |err/u| < 1/3: {within_13}/{len(T_ref)} ({100*within_13/len(T_ref):.1f}%)")

        # Our MM result
        mm_map = {'He4_Ceps': 'He4_He4_C_jiedian_k=1', 'He3_Ceps': 'He3_He3_C_jiedian_k=1'}
        mm_emax = load_mm_emax(mm_map[key])
        if mm_emax:
            print(f"    Our MM:             max|err/u| = {mm_emax:.4f}")
            if emax > 0:
                print(f"    MM/Garberoglio improvement: {emax/mm_emax:.1f}x")
        print()

        all_results.append({
            'dataset': key,
            'N': int(len(T_ref)),
            'T_range': [float(T_ref[0]), float(T_ref[-1])],
            'garberoglio_emax': float(emax),
            'garberoglio_erms': float(erms),
            'garberoglio_emax_self': float(emax_self),
            'mm_emax': float(mm_emax) if mm_emax else None,
        })

    # Summary
    print("=" * 90)
    print("COMPARISON: Garberoglio (2024) Cε Correlation vs Our MM")
    print("=" * 90)
    header = f"{'Dataset':<15} {'N':>4}  {'Garberoglio |r|max':>18}  {'MM |r|max':>12}  {'MM/Garb':>10}"
    print(header)
    print("-" * 70)
    for r in all_results:
        mm_str = f"{r['mm_emax']:.4f}" if r['mm_emax'] else "N/A"
        ratio = f"{r['garberoglio_emax']/r['mm_emax']:.1f}x" if r['mm_emax'] and r['garberoglio_emax'] > 0 else "---"
        print(f"{r['dataset']:<15} {r['N']:>4}  {r['garberoglio_emax']:>18.4f}  {mm_str:>12}  {ratio:>10}")

    # Save
    out_dir = os.path.join(BASE, 'results', 'garberoglio_ceps_comparison')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'garberoglio_ceps_comparison.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {out_dir}/garberoglio_ceps_comparison.json")


if __name__ == '__main__':
    main()
