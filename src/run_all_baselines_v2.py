"""
Run ALL baselines on ALL 25 datasets including H&G Ne/Ar extension.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
import json, os, glob, sys, warnings
warnings.filterwarnings('ignore')

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')

# ---- Map garbled paths to real paths ----
CSV_MAP = {}
all_csvs = glob.glob(os.path.join(DATA_ROOT, '**', '*.csv'), recursive=True)
for c in all_csvs:
    basename = os.path.basename(c).lower()
    CSV_MAP[basename] = c


def find_csv_real(data_file_ref, summary_dname):
    """Find CSV using multiple strategies."""
    # Strategy 1: direct path
    fpath = os.path.join(DATA_ROOT, data_file_ref)
    if os.path.exists(fpath):
        return fpath

    # Strategy 2: glob basename
    basename = os.path.basename(data_file_ref)
    if basename in CSV_MAP:
        return CSV_MAP[basename]

    # Strategy 3: glob search
    matches = glob.glob(os.path.join(DATA_ROOT, '**', basename), recursive=True)
    if matches:
        return matches[0]

    # Strategy 4: match by directory name patterns
    dname_lower = summary_dname.lower()
    gas = None
    for g in ['he3', 'he4', 'ne', 'ar', 'kr']:
        if g in dname_lower:
            gas = g
            break

    # Acoustic beta_a datasets
    if ('acoustic' in summary_dname or 'beita' in summary_dname.lower() or 'beta_a' in summary_dname.lower()):
        target = basename.replace(' ', '')
        for name, path in CSV_MAP.items():
            if target in name.replace(' ', ''):
                return path

    # Natural isotope Ne datasets
    if 'natural' in dname_lower:
        for name, path in CSV_MAP.items():
            if 'natural' in name.lower():
                return path

    return None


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
    # Sort by T for spline
    idx = np.argsort(T)
    T_s, Y_s, u_s = T[idx], Y[idx], u[idx]
    inverse_idx = np.argsort(idx)  # to map residuals back

    residuals = np.zeros(N)
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        T_train, Y_train = T_s[mask], Y_s[mask]
        try:
            cs = CubicSpline(T_train, Y_train, bc_type='natural', extrapolate=True)
            Y_pred = cs(T_s[i])
            residuals[inverse_idx[i]] = abs(Y_pred - Y_s[i]) / u_s[i]
        except Exception:
            residuals[inverse_idx[i]] = np.inf

    finite = residuals[np.isfinite(residuals)]
    if len(finite) == 0:
        return np.inf
    return np.max(finite)


def eval_ols_rational(T, Y, u, num_deg, den_deg, n_restarts=5):
    u_norm, xmin, xmax = normalise(np.log(T))
    n_params = num_deg + 1 + den_deg

    def rational_eval(params, x):
        p = params[:num_deg + 1]
        h = params[num_deg + 1:]
        return poly_eval(p, x) / poly_eval(np.concatenate([[1.0], h]), x)

    def residual(params, x, y):
        return rational_eval(params, x) - y

    best_loss = np.inf
    best_params = None

    for _ in range(n_restarts):
        p0 = np.random.randn(n_params) * 0.1
        p0[num_deg + 1:] *= 0.01
        try:
            res = least_squares(residual, p0, args=(u_norm, Y),
                                method='trf', loss='linear',
                                max_nfev=2000, xtol=1e-10, ftol=1e-10)
            cost = res.cost
            if cost < best_loss:
                best_loss = cost
                best_params = res.x
        except Exception:
            continue

    if best_params is None:
        return np.inf

    y_pred = rational_eval(best_params, u_norm)
    return np.max(np.abs(y_pred - Y) / u)


def eval_gpr(T, Y, u):
    N = len(T)
    X = np.log(T).reshape(-1, 1)
    y_mean, y_std = np.mean(Y), np.std(Y)
    if y_std < 1e-15:
        y_std = 1.0
    y_norm = (Y - y_mean) / y_std
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-6)
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                   normalize_y=False, alpha=1e-10)
    train_emax = np.inf
    try:
        gp.fit(X_scaled, y_norm)
        y_pred_norm = gp.predict(X_scaled)
        y_pred = y_pred_norm * y_std + y_mean
        train_emax = np.max(np.abs(y_pred - Y) / u)
    except Exception:
        return train_emax, np.inf

    cv_emax = np.inf
    try:
        if N <= 50:
            cv = LeaveOneOut()
        else:
            cv = KFold(n_splits=5, shuffle=True, random_state=42)
        y_cv_norm = cross_val_predict(gp, X_scaled, y_norm, cv=cv, n_jobs=1)
        y_cv = y_cv_norm * y_std + y_mean
        cv_emax = np.max(np.abs(y_cv - Y) / u)
    except Exception:
        pass

    return train_emax, cv_emax


def main():
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    print(f"Experiment dir: {os.path.basename(lit_dir)}")
    print()

    all_results = []
    skipped = []
    count = 0

    for dname in sorted(os.listdir(lit_dir)):
        sf = os.path.join(lit_dir, dname, 'summary.json')
        pf = os.path.join(lit_dir, dname, 'parameters.json')
        if not os.path.exists(sf) or not os.path.exists(pf):
            continue

        with open(sf, 'r', encoding='utf-8', errors='replace') as f:
            s = json.load(f)
        with open(pf, 'r', encoding='utf-8', errors='replace') as f:
            p = json.load(f)

        data_file = s.get('file', '')
        fpath = find_csv_real(data_file, dname)

        if fpath is None:
            # Try harder: match by gas + N + T_range
            gas = s['gas']
            N = s['data_points']
            T_range = s.get('T_range', [0, 0])
            for name, path in CSV_MAP.items():
                # Skip already-matched files
                if path in [r.get('fpath', '') for r in all_results]:
                    continue
                # Try loading and matching
                pass
            skipped.append((dname, data_file))
            continue

        T, Y, u = load_csv(fpath)
        if T is None:
            skipped.append((dname, f'load_failed: {fpath}'))
            continue

        gas = s['gas']
        N = s['data_points']
        mm_emax = s['best']['mm_max_err_u']
        nd, dd = p['num_deg'], p['den_deg']
        count += 1

        # Pick a short label
        short_label = dname.replace('_', ' ')[:35]

        # Cubic spline
        spline_emax = eval_spline_cv(T, Y, u)
        sp_s = f"{spline_emax:.1f}" if np.isfinite(spline_emax) else "FAIL"

        # OLS-Rational
        ols_emax = eval_ols_rational(T, Y, u, nd, dd)
        ol_s = f"{ols_emax:.3f}" if np.isfinite(ols_emax) else "FAIL"

        # GPR (skip for N > 500)
        if N <= 500:
            gpr_train, gpr_cv = eval_gpr(T, Y, u)
            gt_s = f"{gpr_train:.3f}" if np.isfinite(gpr_train) else "FAIL"
            gc_s = f"{gpr_cv:.1f}" if np.isfinite(gpr_cv) else "FAIL"
        else:
            gpr_train, gpr_cv = np.inf, np.inf
            gt_s = "---"
            gc_s = "---"

        mm_s = f"{mm_emax:.4f}"
        print(f"[{count:2d}] {short_label:<35} N={N:>4}  sp={sp_s:>10}  ols={ol_s:>12}  gpr_t={gt_s:>12}  gpr_cv={gc_s:>12}  mm={mm_s:>10}")

        all_results.append({
            'dataset': dname,
            'fpath': fpath,
            'gas': gas,
            'N': N, 'nd': nd, 'dd': dd,
            'spline_emax': float(spline_emax) if np.isfinite(spline_emax) else -1,
            'ols_emax': float(ols_emax) if np.isfinite(ols_emax) else -1,
            'gpr_train': float(gpr_train) if np.isfinite(gpr_train) else -1,
            'gpr_cv': float(gpr_cv) if np.isfinite(gpr_cv) else -1,
            'mm_emax': float(mm_emax),
        })

    print(f"\n=== SUMMARY: {count} datasets ===")
    if skipped:
        print(f"Skipped ({len(skipped)}):")
        for d, r in skipped:
            print(f"  {d}: {r}")

    # Stats
    sp_vals = [r['spline_emax'] for r in all_results if r['spline_emax'] > 0]
    ols_vals = [r['ols_emax'] for r in all_results if r['ols_emax'] >= 0]
    gpr_cv_vals = [r['gpr_cv'] for r in all_results if r['gpr_cv'] > 0]
    mm_vals = [r['mm_emax'] for r in all_results if r['mm_emax'] >= 0]

    print(f"\nSpline: median={np.median(sp_vals):.1f}, max={np.max(sp_vals):.1f}, OK(<1)={np.sum(np.array(sp_vals)<1)}/{len(sp_vals)}")
    print(f"OLS-Rat: median={np.median(ols_vals):.3f}, max={np.max(ols_vals):.1f}, OK(<1)={np.sum(np.array(ols_vals)<1)}/{len(ols_vals)}")
    print(f"GPR CV:  median={np.median(gpr_cv_vals):.1f}, max={np.max(gpr_cv_vals):.1f}, OK(<1)={np.sum(np.array(gpr_cv_vals)<1)}/{len(gpr_cv_vals)}")
    print(f"MM:      median={np.median(mm_vals):.4f}, max={np.max(mm_vals):.4f}, OK(<1)={np.sum(np.array(mm_vals)<1)}/{len(mm_vals)}")

    # Save
    out_dir = os.path.join(BASE, 'results', 'all_baselines_v2')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'all_baselines.json'), 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_dir}/all_baselines.json")


if __name__ == '__main__':
    main()
