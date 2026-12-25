"""
P0-2a: Harvey & Garberoglio (2025) phase-shift method quantitative comparison.
Computes B(T) via H&G TAPPS code, compares against Czachorowski 2020 reference data
for He3 and He4 second density virial coefficients.
"""
import numpy as np
import sys, os, json, glob

# Add TAPPS to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'TAPPS'))
from thermophysicalPairProperties import ThermophysicalPairProperties

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')

# Data files
DATASETS = {
    'He3_B': {
        'csv': os.path.join(DATA_ROOT, 'He3_B.csv'),
        'tapps': os.path.join(BASE, 'TAPPS', 'data', 'He3_phase_shift_data.json.bz2'),
        'gas': 'He3',
        'label': r'$^3$He $B_\rho$',
    },
    'He4_B': {
        'csv': os.path.join(DATA_ROOT, 'He4', 'density', 'second_density', 'verified', 'He4_B.csv'),
        'tapps': os.path.join(BASE, 'TAPPS', 'data', 'He4_phase_shift_data.json.bz2'),
        'gas': 'He4',
        'label': r'$^4$He $B_\rho$',
    },
}


def load_csv(fpath):
    data = np.genfromtxt(fpath, delimiter=',', skip_header=1, encoding='utf-8-sig')
    data = data[~np.isnan(data[:, 0])]
    return data[:, 0], data[:, 1], data[:, 2]


def load_mm_result(dname):
    """Load our MM result from summary.json."""
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    sf = os.path.join(lit_dir, dname, 'summary.json')
    if not os.path.exists(sf):
        return None
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    return s['best']['mm_max_err_u']


def main():
    print("=" * 90)
    print("Harvey & Garberoglio (2025) Phase-Shift Method vs Czachorowski 2020 Reference")
    print("=" * 90)
    print()

    results = []

    for key, cfg in DATASETS.items():
        print(f"--- {cfg['label']} ---")

        # Load reference data (Czachorowski 2020)
        T_ref, B_ref, u_ref = load_csv(cfg['csv'])
        print(f"  Reference data: {len(T_ref)} points, T=[{T_ref[0]:.1f}, {T_ref[-1]:.1f}] K")

        # Load TAPPS phase-shift calculator
        pp = ThermophysicalPairProperties(cfg['tapps'])
        print(f"  TAPPS valid range: T=[{pp.Tmin}, {pp.Tmax}] K")

        # Compute B(T) via phase-shift method
        B_hg = np.array([pp.B(float(t)) for t in T_ref])

        # Compute normalized residuals
        residuals = np.abs(B_hg - B_ref) / u_ref
        emax = np.max(residuals)
        erms = np.sqrt(np.mean(residuals**2))

        # Load our MM result
        mm_dname = {'He3_B': 'He3_He3_B', 'He4_B': 'He4_He4_B'}[key]
        mm_emax = load_mm_result(mm_dname)

        print(f"  H&G phase-shift: max|err/u| = {emax:.4f}, rms|err/u| = {erms:.4f}")
        print(f"  Our MM:          max|err/u| = {mm_emax:.4f}")
        print(f"  Worst residual at T = {T_ref[np.argmax(residuals)]:.2f} K")
        print()

        results.append({
            'dataset': cfg['label'],
            'N': len(T_ref),
            'hg_emax': float(emax),
            'hg_erms': float(erms),
            'mm_emax': float(mm_emax) if mm_emax else None,
        })

    # ---- Comparison table ----
    print("=" * 70)
    print("COMPARISON TABLE")
    print("=" * 70)
    print(f"{'Dataset':<20} {'N':>4}  {'H&G |r|max':>12}  {'H&G rms':>10}  {'MM |r|max':>12}")
    print("-" * 65)
    for r in results:
        mm_str = f"{r['mm_emax']:.4f}" if r['mm_emax'] else "N/A"
        print(f"{r['dataset']:<20} {r['N']:>4}  {r['hg_emax']:>12.4f}  {r['hg_erms']:>10.4f}  {mm_str:>12}")

    # ---- Save ----
    out_dir = os.path.join(BASE, 'results', 'hg_comparison')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'hg_comparison.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_dir}/hg_comparison.json")


if __name__ == '__main__':
    main()
