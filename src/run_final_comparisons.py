"""
Final comprehensive comparison: ALL baselines on ALL 25 datasets + H&G Ne/Ar.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
import json, os, glob, sys, io, warnings
warnings.filterwarnings('ignore')
if sys.stdout and hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'TAPPS'))
from thermophysicalPairProperties import ThermophysicalPairProperties

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')
TAPPS_DATA = os.path.join(BASE, 'TAPPS', 'data')

# ---- Build complete CSV map ----
CSV_MAP = {}
for root, dirs, files in os.walk(DATA_ROOT):
    for f in files:
        if f.endswith('.csv'):
            CSV_MAP[f.lower()] = os.path.join(root, f)

# Manual map for garbled-name datasets (keyed by dataset dir name)
MANUAL_CSV_MAP = {
    'He3_He3_beta_a': 'He3_beta_a.csv',
    'He4_He4_beta_a': 'He4_beta_a.csv',
}
# Explicit relative paths for datasets whose summary.json 'file' field is corrupted
DNAME_CSV_MAP = {
    'He3_He3_beta_a': os.path.join('He3', 'acoustic', 'second_acoustic', 'He3_beta_a.csv'),
    'He4_He4_beta_a': os.path.join('He4', 'acoustic', 'second_acoustic', 'He4_beta_a.csv'),
    'Ne_natural': os.path.join('Ne', 'density', 'second_density', 'natural.csv'),
    'Ne_natural_beta_a': os.path.join('Ne', 'acoustic', 'natural_beta_a.csv'),
}


def find_csv(data_file_ref, dname):
    if dname in DNAME_CSV_MAP:
        p = os.path.join(DATA_ROOT, DNAME_CSV_MAP[dname])
        if os.path.exists(p):
            return p
    if dname in MANUAL_CSV_MAP:
        target = MANUAL_CSV_MAP[dname].lower()
        for name, path in CSV_MAP.items():
            if target in name or name in target:
                return path

    basename = os.path.basename(data_file_ref).lower()
    if basename in CSV_MAP:
        return CSV_MAP[basename]
    for name, path in CSV_MAP.items():
        if basename.replace(' ', '') in name.replace(' ', '') or name.replace(' ', '') in basename.replace(' ', ''):
            return path
    matches = glob.glob(os.path.join(DATA_ROOT, '**', basename), recursive=True)
    return matches[0] if matches else None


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


def normalise(x):
    xmin, xmax = x.min(), x.max()
    return 2 * (x - xmin) / (xmax - xmin) - 1, xmin, xmax


def poly_eval(p, x):
    x = np.asarray(x, float)
    y = np.zeros_like(x)
    for c in p[::-1]:
        y = y * x + c
    return y


def eval_spline_cv(T, Y, u):
    N = len(T)
    idx = np.argsort(T)
    T_s, Y_s, u_s = T[idx], Y[idx], u[idx]
    inv = np.argsort(idx)
    residuals = np.zeros(N)
    for i in range(N):
        mask = np.ones(N, dtype=bool); mask[i] = False
        try:
            cs = CubicSpline(T_s[mask], Y_s[mask], bc_type='natural', extrapolate=True)
            residuals[inv[i]] = abs(cs(T_s[i]) - Y_s[i]) / u_s[i]
        except Exception:
            residuals[inv[i]] = np.inf
    finite = residuals[np.isfinite(residuals)]
    if len(finite) == 0:
        return np.inf
    return np.max(finite)


def eval_ols_rational(T, Y, u, nd, dd, n_restarts=5):
    np.random.seed(42)
    u_norm, _, _ = normalise(np.log(T))
    np_ = nd + 1 + dd
    def r_eval(p, x):
        return poly_eval(p[:nd+1], x) / poly_eval(np.concatenate([[1.0], p[nd+1:]]), x)
    def resid(p, x, y):
        return r_eval(p, x) - y
    best_loss, best = np.inf, None
    for _ in range(n_restarts):
        p0 = np.random.randn(np_) * 0.1
        p0[nd+1:] *= 0.01
        try:
            res = least_squares(resid, p0, args=(u_norm, Y), method='trf', loss='linear',
                                max_nfev=2000, xtol=1e-10, ftol=1e-10)
            if res.cost < best_loss:
                best_loss, best = res.cost, res.x
        except: pass
    if best is None:
        return np.inf
    return np.max(np.abs(r_eval(best, u_norm) - Y) / u)


def eval_gpr(T, Y, u):
    np.random.seed(42)
    N = len(T)
    X = np.log(T).reshape(-1, 1)
    y_mean, y_std = np.mean(Y), np.std(Y) or 1.0
    y_norm = (Y - y_mean) / y_std
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-6)
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, normalize_y=False, alpha=1e-10)
    try:
        gp.fit(X_scaled, y_norm)
        yp = gp.predict(X_scaled) * y_std + y_mean
        train = np.max(np.abs(yp - Y) / u)
    except:
        return np.inf, np.inf
    try:
        cv = LeaveOneOut() if N <= 50 else KFold(n_splits=5, shuffle=True, random_state=42)
        ycv = cross_val_predict(gp, X_scaled, y_norm, cv=cv, n_jobs=1) * y_std + y_mean
        cv_e = np.max(np.abs(ycv - Y) / u)
    except:
        cv_e = np.inf
    return train, cv_e


def main():
    # ===== PART 1: All baselines on all 25 datasets =====
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]

    all_results = []
    for dname in sorted(os.listdir(lit_dir)):
        sf = os.path.join(lit_dir, dname, 'summary.json')
        pf = os.path.join(lit_dir, dname, 'parameters.json')
        if not os.path.exists(sf) or not os.path.exists(pf):
            continue

        with open(sf, 'r', encoding='utf-8', errors='replace') as f:
            s = json.load(f)
        with open(pf, 'r', encoding='utf-8', errors='replace') as f:
            p = json.load(f)

        fpath = find_csv(s.get('file', ''), dname)
        if fpath is None:
            print(f"SKIP {dname}: no CSV found")
            continue

        T, Y, u = load_csv(fpath)
        if T is None:
            print(f"SKIP {dname}: load failed")
            continue

        gas, N = s['gas'], s['data_points']
        mm = s['best']['mm_max_err_u']
        nd, dd = p['num_deg'], p['den_deg']

        sp = eval_spline_cv(T, Y, u)
        ol = eval_ols_rational(T, Y, u, nd, dd)
        gt, gc = (np.inf, np.inf) if N > 500 else eval_gpr(T, Y, u)

        sp_s = f"{sp:.1f}" if np.isfinite(sp) else "FAIL"
        ol_s = f"{ol:.1f}" if np.isfinite(ol) else "FAIL"
        gt_s = f"{gt:.2f}" if np.isfinite(gt) and gt < 1e6 else ("---" if N > 500 else "FAIL")
        gc_s = f"{gc:.1f}" if np.isfinite(gc) and gc < 1e6 else ("---" if N > 500 else "FAIL")
        print(f"{dname:<35} N={N:>4}  sp={sp_s:>10}  ols={ol_s:>10}  gt={gt_s:>10}  gc={gc_s:>12}  mm={mm:.4f}")

        all_results.append(dict(dataset=dname, gas=gas, N=N, nd=nd, dd=dd,
                                spline_emax=float(sp) if np.isfinite(sp) else -1,
                                ols_emax=float(ol) if np.isfinite(ol) else -1,
                                gpr_train=float(gt) if np.isfinite(gt) else -1,
                                gpr_cv=float(gc) if np.isfinite(gc) else -1,
                                mm_emax=float(mm)))

    print(f"\n=== Part 1 done: {len(all_results)} datasets ===")

    # Stats
    mm_v = [r['mm_emax'] for r in all_results]
    sp_v = [r['spline_emax'] for r in all_results if r['spline_emax'] > 0]
    ol_v = [r['ols_emax'] for r in all_results if r['ols_emax'] >= 0]
    gc_v = [r['gpr_cv'] for r in all_results if r['gpr_cv'] > 0]
    print(f"Spline: OK(<1)={np.sum(np.array(sp_v)<1)}/{len(sp_v)} median={np.median(sp_v):.1f} max={np.max(sp_v):.0f}")
    print(f"OLS-Rat: OK(<1)={np.sum(np.array(ol_v)<1)}/{len(ol_v)} median={np.median(ol_v):.3f} max={np.max(ol_v):.0f}")
    print(f"GPR CV:  OK(<1)={np.sum(np.array(gc_v)<1)}/{len(gc_v)} median={np.median(gc_v):.1f} max={np.max(gc_v):.0f}")
    print(f"MM:      OK(<1)={np.sum(np.array(mm_v)<1)}/{len(mm_v)} median={np.median(mm_v):.4f} max={np.max(mm_v):.4f}")

    # ===== PART 2: H&G Ne+Ar =====
    print(f"\n=== Part 2: H&G Phase-Shift Ne + Ar ===")
    hg_results = []

    # Ne natural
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
                except:
                    pass

    ne_csv = os.path.join(DATA_ROOT, 'Ne', 'density', 'second_density', 'natural.csv')
    T_ref, Y_ref, u_ref = load_csv(ne_csv)

    # Get TAPPS T range from Ne20
    pp0 = pair_pps.get('20-20')
    if pp0 and T_ref is not None:
        T_min, T_max = pp0.Tmin, pp0.Tmax
        mask = (T_ref >= T_min) & (T_ref <= T_max)
        T_n, Y_n, u_n = T_ref[mask], Y_ref[mask], u_ref[mask]
        print(f"Ne: {len(T_ref)}→{len(T_n)} pts in TAPPS range [{T_min},{T_max}]K")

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
                        except:
                            pass
            B_hg[idx] = s
        res = np.abs(B_hg - Y_n) / u_n
        emax = np.max(res); erms = np.sqrt(np.mean(res**2))
        mm_ne = None
        for r in all_results:
            if r['gas'] == 'Ne' and 'natural' in r['dataset'] and 'acoustic' not in r['dataset']:
                mm_ne = r['mm_emax']; break
        if mm_ne:
            print(f"  Ne Bρ: H&G={emax:.4f}  MM={mm_ne:.4f}  H&G/MM={(emax/mm_ne):.1f}x")
        hg_results.append(dict(dataset='Ne Bρ', N=int(len(T_n)), hg_emax=float(emax), hg_erms=float(erms)))

    # Ar
    ar_ppath = os.path.join(TAPPS_DATA, 'Ar40_phase_shift_data.json.bz2')
    if os.path.exists(ar_ppath):
        pp_ar = ThermophysicalPairProperties(ar_ppath)
        ar_csv = os.path.join(DATA_ROOT, 'Ar', 'density', 'argon_B_with_uncertainty.csv')
        if not os.path.exists(ar_csv):
            ar_csvs = glob.glob(os.path.join(DATA_ROOT, '**', 'argon_B_with_uncertainty.csv'), recursive=True)
            ar_csv = ar_csvs[0] if ar_csvs else None
        if ar_csv:
            T_ref, Y_ref, u_ref = load_csv(ar_csv)
            mask = (T_ref >= pp_ar.Tmin) & (T_ref <= pp_ar.Tmax)
            T_a, Y_a, u_a = T_ref[mask], Y_ref[mask], u_ref[mask]
            print(f"Ar: {len(T_ref)}→{len(T_a)} pts in TAPPS range [{pp_ar.Tmin},{pp_ar.Tmax}]K")

            B_hg = np.array([float(pp_ar.B(float(t))) for t in T_a])
            res = np.abs(B_hg - Y_a) / u_a
            emax = np.max(res); erms = np.sqrt(np.mean(res**2))
            worst = np.argmax(res)
            print(f"  Ar Bρ: H&G={emax:.4f} (worst T={T_a[worst]:.0f}K)")

            # Our MM Ar B
            for r in all_results:
                if 'argon_B' in r['dataset']:
                    mm_ar = r['mm_emax']
                    print(f"  Ar Bρ: H&G={emax:.4f}  MM={mm_ar:.4f}  H&G/MM={emax/mm_ar:.1f}x")
                    hg_results.append(dict(dataset='Ar Bρ', N=int(len(T_a)), hg_emax=float(emax), hg_erms=float(erms)))
                    break

    # ===== Save =====
    out_dir = os.path.join(BASE, 'results', 'final_comparisons')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'all_baselines_seeded_25.json'), 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, 'hg_ne_ar.json'), 'w') as f:
        json.dump(hg_results, f, indent=2)
    print(f"\nSaved to {out_dir}/")


if __name__ == '__main__':
    main()
