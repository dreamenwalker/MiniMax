"""
Rebuild the 25-dataset four-method baseline comparison on the CURRENT footing.

Why: the paper's Table 1 / all_baselines_seeded_25.json snapshot is from
2026-07-15 (pre seed-refit / pre hard-cap). After the 2026-08-20 cap re-fit the
MM column changed, but the OLS column still uses the old (P,Q) for 7 datasets
(the Table 1 caption claims "same (P,Q) as the Chebyshev model"), the GPR
column is a single old run with two values (4He B_eps 0.099, Ar B_eps 0.016)
that have no archived source, and the exception count behind "22 of 25" was
never recounted.

This script recomputes, for all 25 datasets:
  - OLS-Rational at the CURRENT winning (P,Q), seeded with the winning seed
    (same convention as cap_refit's OLS@win rows);
  - GPR (Matern-5/2 + White, sklearn), re-run and archived for every dataset;
  - Spline leave-one-out (natural cubic), unchanged definition;
  - MM: taken from results/2026-08-20_bestofk_paper.json (no refit).
Output: results/2026-09-16_baseline_25_rebuild/summary.json + printed report.

Usage: python src/rebuild_baseline_25.py [--only DNAME]
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import StandardScaler
import json, os, sys, argparse, warnings
warnings.filterwarnings('ignore')

from seed_refit_all import load_csv_generic, resolve_csv, LIT_DIR
from run_baseline_comparison import fit_ols_rational

BASE = os.path.dirname(os.path.abspath(__file__)) + '/..'
OUT_DIR = os.path.join(BASE, 'results', '2026-09-16_baseline_25_rebuild')

# Explicit CSVs for datasets whose summary.json 'file' field is mojibake
DNAME_CSV = {
    'He3_He3_beta_a': os.path.join('He3', 'acoustic', 'second_acoustic', 'He3_beta_a.csv'),
    'He4_He4_beta_a': os.path.join('He4', 'acoustic', 'second_acoustic', 'He4_beta_a.csv'),
    'Ne_natural': os.path.join('Ne', 'density', 'second_density', 'natural.csv'),
    'Ne_natural_beta_a': os.path.join('Ne', 'acoustic', 'natural_beta_a.csv'),
}
DATA_ROOT = os.path.join(BASE, 'dataset')


def find_csv(dname, s):
    p = resolve_csv(s.get('file', ''), s['data_points'])
    if p is not None:
        try:
            T, _, _ = load_csv_generic(p)
            if len(T) == s['data_points']:
                return p
        except Exception:
            pass
    rel = DNAME_CSV.get(dname)
    if rel:
        p2 = os.path.join(DATA_ROOT, rel)
        if os.path.exists(p2):
            return p2
    return None


# ---- baselines: copied verbatim from run_final_comparisons.py (2026-08-13) ----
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
    except Exception:
        return np.inf
    return train


# ---- winning seeds ----
def load_winning_seeds():
    seeds = {}
    cap = json.load(open(os.path.join(BASE, 'results', '2026-08-20_cap_refit',
                                      'summary.json'), encoding='utf-8'))
    for r in cap['results']:
        if 'error' not in r:
            seeds[r['dname']] = r['win_seed']
    for sub in ('2026-08-19_seed_refit_all', '2026-08-19_seed_refit_patch4'):
        p = os.path.join(BASE, 'results', sub, 'summary.json')
        if not os.path.exists(p):
            continue
        for r in json.load(open(p, encoding='utf-8'))['results']:
            if 'error' in r or r['dname'] in seeds:
                continue
            per = r.get('per_seed')
            if per:
                w = min(per, key=lambda x: x['best_mm'])
                seeds[r['dname']] = w['seed']
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None)
    args = ap.parse_args()

    paper = json.load(open(os.path.join(BASE, 'results', '2026-08-20_bestofk_paper.json'),
                           encoding='utf-8'))
    seeds = load_winning_seeds()
    os.makedirs(OUT_DIR, exist_ok=True)

    out = []
    for row in paper:
        dname = row['dname']
        if args.only and dname != args.only:
            continue
        sf = os.path.join(LIT_DIR, dname, 'summary.json')
        s = json.load(open(sf, encoding='utf-8', errors='replace'))
        fpath = find_csv(dname, s)
        if fpath is None:
            print('SKIP %s: CSV not found' % dname, flush=True)
            out.append(dict(dname=dname, error='CSV not found'))
            continue
        T, Y, u = load_csv_generic(fpath)
        nd, dd = row['deg']
        seed = seeds.get(dname, 42)

        sp = eval_spline_cv(T, Y, u)
        np.random.seed(seed)
        _, ol = fit_ols_rational(T, Y, u, nd, dd, n_restarts=6)
        gt = eval_gpr(T, Y, u)

        mm = row['mm']
        methods = {'mm': mm, 'ols': ol, 'gpr': gt, 'spline': sp}
        beaten_by = [k for k, v in methods.items()
                     if k != 'mm' and np.isfinite(v) and v < mm]
        rec = dict(dname=dname, gas=row['gas'], coef=row['coef'], N=row['N'],
                   deg=list(row['deg']), seed=seed,
                   mm=float(mm),
                   ols=float(ol) if np.isfinite(ol) else -1,
                   gpr=float(gt) if np.isfinite(gt) else -1,
                   spline=float(sp) if np.isfinite(sp) else -1,
                   mm_lowest=(len(beaten_by) == 0), beaten_by=beaten_by)
        out.append(rec)
        print('%-34s N=%4d deg=(%d,%d) seed=%d  mm=%.4f ols=%.4g gpr=%.4g sp=%.4g  %s'
              % (dname, row['N'], nd, dd, seed, mm, ol, gt, sp,
                 'MM-BEST' if rec['mm_lowest'] else 'BEATEN BY ' + ','.join(beaten_by)),
              flush=True)

    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    ok = [r for r in out if 'error' not in r]
    beaten = [r for r in ok if not r['mm_lowest']]
    print('\n=== %d datasets; MM lowest among four on %d of %d ==='
          % (len(ok), len(ok) - len(beaten), len(ok)))
    for r in beaten:
        print('  BEATEN: %-34s mm=%.4f  by %s' %
              (r['dname'], r['mm'], ', '.join('%s=%.4g' % (b, r[b]) for b in r['beaten_by'])))
    ols_loss = [r for r in ok if 'ols' in r['beaten_by']]
    gpr_loss = [r for r in ok if 'gpr' in r['beaten_by']]
    sp_loss = [r for r in ok if 'spline' in r['beaten_by']]
    print('OLS beats MM on %d; GPR beats MM on %d; spline beats MM on %d'
          % (len(ols_loss), len(gpr_loss), len(sp_loss)))
    print('WROTE:', os.path.join(OUT_DIR, 'summary.json'))


if __name__ == '__main__':
    main()
