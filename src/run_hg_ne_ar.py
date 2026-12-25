"""
H&G phase-shift on Ne and Ar second density virial coefficients.
Clips reference data to TAPPS valid T range.
"""
import numpy as np
import sys, os, json, glob

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'TAPPS'))
from thermophysicalPairProperties import ThermophysicalPairProperties

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')
TAPPS_DATA = os.path.join(BASE, 'TAPPS', 'data')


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
        return None, None, None
    data = data[~np.isnan(data[:, 0])]
    return data[:, 0], data[:, 1], data[:, 2]


def main():
    print("=" * 90)
    print("H&G Phase-Shift: Ne and Ar Second Density Virial Coefficients")
    print("=" * 90)
    results = []

    # ---- Neon (natural isotope mixture) ----
    print("\n--- Neon (natural) B ---")
    x_ne = {'20': 0.9048, '21': 0.0027, '22': 0.0925}
    isotopes = ['20', '21', '22']

    pair_pps = {}
    for a in isotopes:
        for b in isotopes:
            key = f'{a}-{b}'
            if key in pair_pps or f'{b}-{a}' in pair_pps:
                continue
            fname = f'Ne{a}_phase_shift_data.json.bz2' if a == b else f'Ne{min(a,b)}-Ne{max(a,b)}_phase_shift_data.json.bz2'
            fpath = os.path.join(TAPPS_DATA, fname)
            if os.path.exists(fpath):
                try:
                    pair_pps[key] = ThermophysicalPairProperties(fpath)
                    print(f"  Loaded {fname}")
                except Exception as e:
                    print(f"  FAILED {fname}: {e}")

    ne_csv = os.path.join(DATA_ROOT, 'Ne', 'density', 'second_density', 'natural.csv')
    T_ref, Y_ref, u_ref = load_csv(ne_csv)

    pp0 = pair_pps.get('20-20')
    if pp0 and T_ref is not None:
        T_min, T_max = pp0.Tmin, pp0.Tmax
        mask = (T_ref >= T_min) & (T_ref <= T_max)
        T_n, Y_n, u_n = T_ref[mask], Y_ref[mask], u_ref[mask]
        print(f"  Reference: {len(T_ref)} pts; using {len(T_n)} pts in TAPPS range [{T_min}, {T_max}] K")

        B_hg = np.zeros(len(T_n))
        for idx, tv in enumerate(T_n):
            s = 0.0
            for a in isotopes:
                for b in isotopes:
                    k = f'{a}-{b}'
                    rk = f'{b}-{a}'
                    pp = pair_pps.get(k) or pair_pps.get(rk)
                    if pp:
                        try:
                            s += x_ne[a] * x_ne[b] * float(pp.B(float(tv)))
                        except Exception:
                            pass
            B_hg[idx] = s

        res = np.abs(B_hg - Y_n) / u_n
        emax = np.max(res)
        erms = np.sqrt(np.mean(res**2))
        worst = np.argmax(res)
        print(f"  H&G Ne B: max|err/u| = {emax:.4f}, rms = {erms:.4f}")
        print(f"  Worst at T = {T_n[worst]:.1f} K: |err/u| = {res[worst]:.4f}")
        results.append({'dataset': 'Ne B', 'N': int(len(T_n)), 'hg_emax': float(emax), 'hg_erms': float(erms)})

    # ---- Argon (Ar40) ----
    print("\n--- Argon B ---")
    ar_ppath = os.path.join(TAPPS_DATA, 'Ar40_phase_shift_data.json.bz2')
    if os.path.exists(ar_ppath):
        pp_ar = ThermophysicalPairProperties(ar_ppath)
        print(f"  Loaded Ar40, TAPPS range [{pp_ar.Tmin}, {pp_ar.Tmax}] K")

        ar_csv = os.path.join(DATA_ROOT, 'Ar', 'density', 'argon_B_with_uncertainty.csv')
        if not os.path.exists(ar_csv):
            ar_csvs = glob.glob(os.path.join(DATA_ROOT, '**', 'argon_B_with_uncertainty.csv'), recursive=True)
            ar_csv = ar_csvs[0] if ar_csvs else None

        if ar_csv:
            T_ref, Y_ref, u_ref = load_csv(ar_csv)
            mask = (T_ref >= pp_ar.Tmin) & (T_ref <= pp_ar.Tmax)
            T_a, Y_a, u_a = T_ref[mask], Y_ref[mask], u_ref[mask]
            print(f"  Reference: {len(T_ref)} pts; using {len(T_a)} pts in TAPPS range [{pp_ar.Tmin}, {pp_ar.Tmax}] K")

            B_hg = np.array([float(pp_ar.B(float(t))) for t in T_a])
            res = np.abs(B_hg - Y_a) / u_a
            emax = np.max(res)
            erms = np.sqrt(np.mean(res**2))
            worst = np.argmax(res)
            print(f"  H&G Ar B: max|err/u| = {emax:.4f}, rms = {erms:.4f}")
            print(f"  Worst at T = {T_a[worst]:.1f} K: |err/u| = {res[worst]:.4f}")
            results.append({'dataset': 'Ar B', 'N': int(len(T_a)), 'hg_emax': float(emax), 'hg_erms': float(erms)})

    # ---- Compare with our MM ----
    print("\n" + "=" * 80)
    mm_map = {'Ne B': 'Ne_natural', 'Ar B': 'Ar_argon_B_with_uncertainty'}
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]

    for r in results:
        sf = os.path.join(lit_dir, mm_map[r['dataset']], 'summary.json')
        mm_emax = None
        if os.path.exists(sf):
            with open(sf, 'r', encoding='utf-8', errors='replace') as f:
                s = json.load(f)
            mm_emax = s['best']['mm_max_err_u']
        ratio = f"{r['hg_emax']/mm_emax:.1f}x" if mm_emax and mm_emax > 0 else "---"
        mm_s = f"{mm_emax:.4f}" if mm_emax else "---"
        print(f"  {r['dataset']}: H&G={r['hg_emax']:.4f}  MM={mm_s}  H&G/MM={ratio}")

    out_dir = os.path.join(BASE, 'results', 'hg_ne_ar_comparison')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'hg_ne_ar.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_dir}/hg_ne_ar.json")


if __name__ == '__main__':
    main()
