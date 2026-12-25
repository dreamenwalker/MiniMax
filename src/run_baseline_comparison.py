"""
P0-1: Run OLS-Rational and GPR baselines on representative datasets.
Compare against existing Chebyshev WLS and MM results from summary.json.
"""
import numpy as np
from scipy.optimize import least_squares, minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
import json, os, glob, sys, warnings
warnings.filterwarnings('ignore')
import time
from sklearn.model_selection import LeaveOneOut, cross_val_predict, KFold
warnings.filterwarnings('ignore')

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')

# ---- Representative datasets ----
REPRESENTATIVE = [
    'He3_He3_C',       # 68 pts, challenging third density
    'He4_He4_C',       # 78 pts, challenging third density
    'He3_He3_B',       # 122 pts, moderate second density
    'Ar_argon_B_with_uncertainty',  # 426 pts, Class B second density
    'He3_Beps_He3_k1', # 2031 pts, large-N dielectric
    'Ne_NE20_C',       # 31 pts, only Class D
]


# ============================================================
# Helpers
# ============================================================
def load_csv_data(fpath):
    """Load CSV, return (T, Y, u). Handles various encodings."""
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


def normalise(x):
    """Map x into [-1, 1]."""
    xmin, xmax = x.min(), x.max()
    return 2 * (x - xmin) / (xmax - xmin) - 1, xmin, xmax


def poly_eval(p, x):
    """Standard monomial polynomial evaluation (Horner)."""
    x = np.asarray(x, float)
    y = np.zeros_like(x)
    for c in p[::-1]:
        y = y * x + c
    return y


def cheby_eval(c, x):
    """Chebyshev series evaluation on [-1, 1]."""
    x = np.asarray(x, float)
    n = len(c)
    if n == 0:
        return np.zeros_like(x)
    if n == 1:
        return np.full_like(x, c[0])
    a = np.ones_like(x)
    b = x
    v = c[0] + c[1] * x
    for k in range(2, n):
        d = 2 * x * b - a
        v = v + c[k] * d
        a, b = b, d
    return v


# ============================================================
# OLS-Rational: monomial basis, unweighted least squares
# ============================================================
def fit_ols_rational(T, Y, u, num_deg, den_deg, n_restarts=6):
    """Fit rational function with monomial basis, no uncertainty weighting."""
    u_norm, xmin, xmax = normalise(np.log(T))
    n_params = num_deg + 1 + den_deg  # p_0...p_P, h_1...h_Q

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
        # Ensure denominator starts positive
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
        return None, np.inf

    y_pred = rational_eval(best_params, u_norm)
    err_u = np.abs(y_pred - Y) / u
    return best_params, np.max(err_u)


# ============================================================
# GPR: Matern-5/2 kernel on ln(T)
# ============================================================
def fit_gpr(T, Y, u, N_cv_threshold=130):
    """Gaussian Process Regression with Matern-5/2 kernel.
    Returns (train_emax, cv_emax) — cv_emax=np.nan if N > threshold (too slow).
    """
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
    except Exception as e:
        print(f"    GPR train failed: {e}")
        return np.inf, np.inf

    # Cross-validation: LOO for N <= threshold, 5-fold for larger N
    cv_emax = np.nan
    try:
        if N <= N_cv_threshold:
            # Leave-One-Out CV
            print(f"    GPR LOO-CV ({N} points, may take a while)...")
            loo = LeaveOneOut()
            y_cv_norm = cross_val_predict(gp, X_scaled, y_norm, cv=loo, n_jobs=1)
            y_cv = y_cv_norm * y_std + y_mean
            cv_emax = np.max(np.abs(y_cv - Y) / u)
        else:
            # 5-fold CV for large N
            print(f"    GPR 5-fold CV (N={N})...")
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            y_cv_norm = cross_val_predict(gp, X_scaled, y_norm, cv=kf, n_jobs=1)
            y_cv = y_cv_norm * y_std + y_mean
            cv_emax = np.max(np.abs(y_cv - Y) / u)
    except Exception as e:
        print(f"    GPR CV failed: {e}")
        cv_emax = np.inf

    return train_emax, cv_emax


# ============================================================
# Main comparison loop
# ============================================================
def main():
    lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
    lit_dir = lit_dirs[-1]
    print(f"Experiment dir: {os.path.basename(lit_dir)}\n")

    results = []

    for dname in REPRESENTATIVE:
        print(f"--- {dname} ---")
        sf = os.path.join(lit_dir, dname, 'summary.json')
        pf = os.path.join(lit_dir, dname, 'parameters.json')
        if not os.path.exists(sf):
            print(f"  SKIP: no summary.json")
            continue

        with open(sf, 'r', encoding='utf-8', errors='replace') as f:
            s = json.load(f)
        with open(pf, 'r', encoding='utf-8', errors='replace') as f:
            p = json.load(f)

        # Load data
        data_file = s['file']
        fpath = os.path.join(DATA_ROOT, data_file)
        if not os.path.exists(fpath):
            matches = glob.glob(os.path.join(DATA_ROOT, '**', os.path.basename(data_file)), recursive=True)
            fpath = matches[0] if matches else None
        if fpath is None or not os.path.exists(fpath):
            print(f"  Data file not found: {data_file}")
            continue

        T, Y, u = load_csv_data(fpath)
        print(f"  Loaded {len(T)} points, T=[{T[0]:.1f}, {T[-1]:.1f}]")

        # Existing results
        wls_emax = s['best']['wls_max_err_u']
        mm_emax = s['best']['mm_max_err_u']
        nd, dd = p['num_deg'], p['den_deg']

        # ---- OLS-Rational (monomial, same degree as Chebyshev WLS) ----
        print(f"  OLS-Rational (P={nd}, Q={dd})...")
        ols_params, ols_emax = fit_ols_rational(T, Y, u, nd, dd)
        if ols_emax == np.inf:
            # Try lower degree
            print(f"  OLS-Rational failed at (P={nd},Q={dd}), trying (P={min(nd,10)},Q={min(dd,8)})...")
            ols_params, ols_emax = fit_ols_rational(T, Y, u, min(nd, 10), min(dd, 8))

        # ---- GPR (Matern-5/2) ----
        print(f"  GPR...")
        gpr_train, gpr_cv = fit_gpr(T, Y, u)

        gas = s['gas']
        cv_str = f"CV={gpr_cv:.3f}" if not np.isnan(gpr_cv) else "CV=---"
        print(f"  OLS={ols_emax:.3f}  GPR_train={gpr_train:.3f}  GPR_{cv_str}  WLS={wls_emax:.3f}  MM={mm_emax:.3f}")

        results.append({
            'gas': gas,
            'dataset': dname,
            'N': len(T),
            'P': nd,
            'Q': dd,
            'ols_emax': ols_emax,
            'gpr_train': gpr_train,
            'gpr_cv': gpr_cv,
            'wls_emax': wls_emax,
            'mm_emax': mm_emax,
        })
        print()

    # ---- Print comparison table ----
    print("\n" + "=" * 105)
    print("COMPARISON TABLE (for paper)")
    print("=" * 105)
    header = f"{'Dataset':<25} {'N':>4}  {'OLS':>8}  {'GPR(train)':>10}  {'GPR(CV)':>10}  {'WLS':>8}  {'MM':>8}"
    print(header)
    print("-" * 95)

    for r in results:
        dname_short = r['dataset'].replace('_', '-')[:22]
        ols_str = f"{r['ols_emax']:.3f}" if r['ols_emax'] < 1e6 else "     FAIL"
        gpr_t_str = f"{r['gpr_train']:.3f}" if r['gpr_train'] < 1e6 else "     FAIL"
        gpr_c_str = f"{r['gpr_cv']:.3f}" if not np.isnan(r['gpr_cv']) and r['gpr_cv'] < 1e6 else "       ---"
        wls_str = f"{r['wls_emax']:.3f}"
        mm_str = f"{r['mm_emax']:.3f}"
        print(f"{dname_short:<25} {r['N']:>4}  {ols_str:>8}  {gpr_t_str:>10}  {gpr_c_str:>10}  {wls_str:>8}  {mm_str:>8}")

    # ---- Save results ----
    out_dir = os.path.join(BASE, 'results', 'baseline_comparison')
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, 'comparison.json')
    # Convert numpy types for JSON serialization
    for r in results:
        for k, v in r.items():
            if isinstance(v, (np.floating, np.integer)):
                r[k] = float(v)
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_file}")


if __name__ == '__main__':
    main()
