"""
Run cubic spline, OLS-Rational (monomial), and GPR baseline comparisons
on ALL 25 datasets from the main experiment.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
import json, os, glob, sys, warnings
warnings.filterwarnings('ignore')

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')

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


# ============================================================
# Cubic Spline LOO
# ============================================================
def eval_spline_cv(T, Y, u):
    N = len(T)
    residuals = np.zeros(N)
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        T_train, Y_train = T[mask], Y[mask]
        try:
            cs = CubicSpline(T_train, Y_train, bc_type='natural', extrapolate=True)
            Y_pred = cs(T[i])
            residuals[i] = abs(Y_pred - Y[i]) / u[i]
        except Exception:
            residuals[i] = np.inf
    finite = residuals[np.isfinite(residuals)]
    if len(finite) == 0:
        return np.inf, np.inf
    return np.max(finite), np.sqrt(np.mean(finite**2))


# ============================================================
# OLS-Rational (monomial basis, same (P,Q) as Chebyshev)
# ============================================================
def eval_ols_rational(T, Y, u, num_deg, den_deg, n_restarts=5):
    u_norm, xmin, xmax = normalise(np.log(T))
    n_params = num_deg + 1 + den_deg

    def rational_eval(params, x):
        p = params[:num_deg + 1]
        h = params[num_deg + 1:]
        h_full = np.concatenate([[1.0], h])
        num = poly_eval(p, x)
        den = poly_eval(h_full, x)
        return num / den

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
            if res.cost < best_loss:
                best_loss = res.cost
                best_params = res.x
        except Exception:
            continue

    if best_params is None:
        return np.inf
    y_pred = rational_eval(best_params, u_norm)
    return np.max(np.abs(y_pred - Y) / u)


# ============================================================
# GPR (Matern-5/2)
# ============================================================
def eval_gpr(T, Y, u):
    N = len(T)
    X = np.log(T).reshape(-1, 1)
    y_mean, y_std = np.mean(Y), np.std(Y)
    y_norm = (Y - y_mean) / y_std
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1e-6)
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5,
                                   normalize_y=False, alpha=1e-10)
    try:
        gp.fit(X_scaled, y_norm)
        y_pred_norm = gp.predict(X_scaled)
        y_pred = y_pred_norm * y_std + y_mean
        train_emax = np.max(np.abs(y_pred - Y) / u)
    except Exception:
        return np.inf, np.inf

    # 5-fold CV for large N, LOO for small N
    cv_emax = np.inf
    try:
        from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
        if N <= 50:
            loo = LeaveOneOut()
            y_cv_norm = cross_val_predict(gp, X_scaled, y_norm, cv=loo, n_jobs=1)
        else:
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            y_cv_norm = cross_val_predict(gp, X_scaled, y_norm, cv=kf, n_jobs=1)
        y_cv = y_cv_norm * y_std + y_mean
        cv_emax = np.max(np.abs(y_cv - Y) / u)
    except Exception:
        pass

    return train_emax, cv_emax


def find_csv(data_file_rel, dname):
    """Find CSV given the relative path from summary.json"""
    # Try direct path
    fpath = os.path.join(DATA_ROOT, data_file_rel)
    if os.path.exists(fpath):
        return fpath
    # Try glob with basename
    basename = os.path.basename(data_file_rel)
    matches = glob.glob(os.path.join(DATA_ROOT, '**', basename), recursive=True)
    if matches:
        return matches[0]
    # Try alternative encodings of the path
    # Common pattern: look for the dname pattern in data_root
    matches = glob.glob(os.path.join(DATA_ROOT, '**', '*.csv'), recursive=True)
    # For now, return None and let caller handle
    return None


def main():
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    print(f"Experiment dir: {os.path.basename(lit_dir)}")
    print()

    all_results = []
    skipped = []

    for dname in sorted(os.listdir(lit_dir)):
        sf = os.path.join(lit_dir, dname, 'summary.json')
        pf = os.path.join(lit_dir, dname, 'parameters.json')
        if not os.path.exists(sf) or not os.path.exists(pf):
            continue

        with open(sf, 'r', encoding='utf-8', errors='replace') as f:
            s = json.load(f)
        with open(pf, 'r', encoding='utf-8', errors='replace') as f:
            p = json.load(f)

        # Find data file
        data_file = s.get('file', '')
        fpath = find_csv(data_file, dname)
        if fpath is None:
            # Try directly with known patterns
            basename = os.path.basename(data_file)
            matches = glob.glob(os.path.join(DATA_ROOT, '**', basename), recursive=True)
            if matches:
                fpath = matches[0]

        if fpath is None:
            skipped.append(dname)
            continue

        T, Y, u = load_csv(fpath)
        if T is None:
            skipped.append(dname)
            continue

        gas = s['gas']
        N = s['data_points']
        mm_emax = s['best']['mm_max_err_u']
        nd, dd = p['num_deg'], p['den_deg']

        print(f"{dname:<35} {gas:<4} N={N:>4} ({nd},{dd})", end=' ')

        # Cubic spline
        spline_emax, spline_erms = eval_spline_cv(T, Y, u)
        print(f" spline={spline_emax:.1f}", end='', flush=True)

        # OLS-Rational
        ols_emax = eval_ols_rational(T, Y, u, nd, dd)
        print(f" ols={ols_emax:.3f}", end='', flush=True)

        # GPR
        if N <= 500:
            gpr_train, gpr_cv = eval_gpr(T, Y, u)
            print(f" gpr_train={gpr_train:.3f} gpr_cv={gpr_cv:.1f}")
        else:
            # Skip GPR for very large datasets (too slow)
            gpr_train, gpr_cv = np.inf, np.inf
            print(f" gpr=SKIP(N>500)")

        all_results.append({
            'dataset': dname,
            'gas': gas,
            'N': N,
            'nd': nd, 'dd': dd,
            'spline_emax': float(spline_emax) if np.isfinite(spline_emax) else -1,
            'ols_emax': float(ols_emax) if np.isfinite(ols_emax) else -1,
            'gpr_train': float(gpr_train) if np.isfinite(gpr_train) else -1,
            'gpr_cv': float(gpr_cv) if np.isfinite(gpr_cv) else -1,
            'mm_emax': float(mm_emax),
        })

    print(f"\nProcessed {len(all_results)} datasets, skipped {len(skipped)}")
    if skipped:
        print(f"Skipped: {skipped}")

    # Save
    out_dir = os.path.join(BASE, 'results', 'all_baselines_comparison')
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'all_baselines.json'), 'w') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Summary table
    print(f"\n{'Dataset':<35} {'N':>4} {'Spline':>10} {'OLS-Rat':>10} {'GPR_tr':>10} {'GPR_cv':>10} {'Our MM':>10}")
    print("-" * 95)
    for r in all_results:
        sp = f"{r['spline_emax']:.1f}" if r['spline_emax'] > 0 else "FAIL"
        ol = f"{r['ols_emax']:.2f}" if r['ols_emax'] >= 0 else "FAIL"
        gt = f"{r['gpr_train']:.2f}" if r['gpr_train'] >= 0 else "---"
        gc = f"{r['gpr_cv']:.1f}" if r['gpr_cv'] >= 0 else "---"
        mm = f"{r['mm_emax']:.4f}"
        print(f"{r['dataset']:<35} {r['N']:>4} {sp:>10} {ol:>10} {gt:>10} {gc:>10} {mm:>10}")

    print(f"\nSaved to {out_dir}/all_baselines.json")


if __name__ == '__main__':
    main()
