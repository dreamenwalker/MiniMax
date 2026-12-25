"""Compare WLS and minimax fits over a grid of degrees and fixed random seeds.

Usage:
  python src/seed_refit_all.py [--only DNAME] [--seeds 42,43,44,45,46]
"""
import numpy as np
from scipy.optimize import least_squares, minimize
import json, os, sys, io, argparse
from datetime import date

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

BASE = os.path.dirname(os.path.abspath(__file__)) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')
LIT_DIR = os.path.join(BASE, 'results', '2026-07-15_all_gases_literature')
DATE = date.today().isoformat()
OUT_DIR = os.path.join(BASE, 'results', f'{DATE}_seed_refit_all')

# Match the restart count in experiment_all_gases.py.
N_RESTARTS = 3


def cheby_eval(c, x):
    x = np.asarray(x, float); n = len(c)
    if n == 0: return np.zeros_like(x)
    if n == 1: return np.full_like(x, c[0])
    v = np.full_like(x, c[0])
    if n >= 2: v = v + c[1]*x
    if n > 2:
        a, b = np.ones_like(x), x
        for k in range(2, n):
            d = 2*x*b - a; v = v + c[k]*d; a, b = b, d
    return v


def cheby_basis(x, d):
    x = np.atleast_1d(x).flatten(); N = len(x)
    B = np.zeros((N, d+1))
    if d >= 0: B[:, 0] = 1
    if d >= 1: B[:, 1] = x
    for k in range(2, d+1): B[:, k] = 2*x*B[:, k-1] - B[:, k-2]
    return B


def fit_wls(u, y, uy, nd, dd, n_restarts=N_RESTARTS):
    Nn = nd + 1
    def rw(t, uv, yv, uyv):
        p = t[:Nn]; h = t[Nn:]
        n = cheby_eval(p, uv); d = 1 + cheby_eval(np.concatenate([[0.], h]), uv)
        return (n/d - yv)/uyv
    bc, bx = np.inf, None
    for _ in range(n_restarts):
        B = cheby_basis(u, nd)
        p0 = np.linalg.lstsq(B, y, rcond=None)[0].flatten()
        h0 = np.random.randn(dd)*0.02
        t0 = np.concatenate([p0, h0])
        try:
            r = least_squares(rw, t0, args=(u, y, uy), method='trf', loss='huber',
                              f_scale=0.5, max_nfev=1000, xtol=1e-10)
            r = least_squares(rw, r.x, args=(u, y, uy), method='trf', loss='linear',
                              max_nfev=1000, xtol=1e-12)
            cost = np.max(np.abs(rw(r.x, u, y, uy)))
            if cost < bc: bc, bx = cost, r.x
        except Exception:
            pass
    return bx, bc


def do_mm(tw, u, y, uy, Nn):
    def m(t, uv):
        p = t[:Nn]; h = t[Nn:]
        n = cheby_eval(p, uv); d = 1 + cheby_eval(np.concatenate([[0.], h]), uv)
        return n/d
    def obj(t): return np.max(np.abs(m(t, u) - y)/uy)
    r = minimize(obj, tw, method='Nelder-Mead',
                 options={'maxiter': 2000, 'xatol': 1e-8, 'fatol': 1e-8, 'adaptive': True})
    return r.x, np.max(np.abs(m(r.x, u) - y)/uy)


def make_u(xf, Tv, Tmin, Tmax):
    if xf == 'ln': xr = np.log(Tv); xmin = np.log(Tmin); xmax = np.log(Tmax)
    elif xf == 'raw': xr = Tv.copy(); xmin = Tmin; xmax = Tmax
    elif xf == 'asinh': xr = np.arcsinh(np.log(Tv)); xmin = np.arcsinh(np.log(Tmin)); xmax = np.arcsinh(np.log(Tmax))
    return 2*(xr - xmin)/(xmax - xmin) - 1, xmin, xmax


def load_csv_generic(path):
    for enc in ['utf-8-sig', 'utf-8', 'gbk', 'latin-1']:
        try:
            data = np.genfromtxt(path, delimiter=',', skip_header=1, encoding=enc, usecols=(0, 1, 2))
            if len(data) > 0 and not np.all(np.isnan(data[:, 0])):
                break
        except Exception:
            continue
    data = data[~np.isnan(data[:, 0])]
    return data[:, 0], data[:, 1], data[:, 2]


def get_degrees(N):
    if N < 20:   return [(6, 4), (8, 6)]
    if N < 40:   return [(8, 6), (10, 8), (12, 10)]
    if N < 60:   return [(10, 8), (12, 10), (14, 12)]
    return [(12, 10), (14, 12), (14, 14), (16, 16)]


CSV_MAP = {}
for root, dirs, files in os.walk(DATA_ROOT):
    for f in files:
        if f.endswith('.csv'):
            CSV_MAP[f.lower()] = os.path.join(root, f)


def resolve_csv(data_file_ref, N_expected):
    basename = os.path.basename(data_file_ref).lower()
    cands = [p for name, p in CSV_MAP.items() if name == basename
             or basename.replace(' ', '') in name.replace(' ', '')
             or name.replace(' ', '') in basename.replace(' ', '')]
    for p in cands:
        try:
            T, _, _ = load_csv_generic(p)
            if len(T) == N_expected:
                return p
        except Exception:
            continue
    return cands[0] if cands else None


def run_dataset(dname, seeds):
    sf = os.path.join(LIT_DIR, dname, 'summary.json')
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    fpath = resolve_csv(s['file'], s['data_points'])
    if fpath is None:
        return {'dname': dname, 'error': 'CSV not found'}
    T, Y, u = load_csv_generic(fpath)
    N = len(T); Tmin, Tmax = T[0], T[-1]
    saved_mm = s['best']['mm_max_err_u']
    saved_deg = (s['best']['num_deg'], s['best']['den_deg'])
    u_map, _, _ = make_u('ln', T, Tmin, Tmax)

    per_seed = []
    for seed in seeds:
        np.random.seed(seed)
        best_mm, best_deg = np.inf, None
        mm_at_saved = None
        for nd, dd in get_degrees(N):
            Nn = nd + 1
            try:
                tw, _ = fit_wls(u_map, Y, u, nd, dd, n_restarts=N_RESTARTS)
                tm, em = do_mm(tw, u_map, Y, u, Nn)
            except Exception as e:
                print(f"    seed={seed} deg=({nd},{dd}): FAILED ({e})", flush=True)
                continue
            if em < best_mm:
                best_mm, best_deg = em, (nd, dd)
            if (nd, dd) == saved_deg:
                mm_at_saved = em
        per_seed.append({'seed': seed, 'best_mm': best_mm, 'best_deg': list(best_deg),
                         'mm_at_saved': mm_at_saved})

    mm_bestofk = min(p['best_mm'] for p in per_seed)
    mm_vals = [p['best_mm'] for p in per_seed if p['best_mm'] < np.inf]
    mm_mean = float(np.mean(mm_vals)) if mm_vals else None
    mm_std = float(np.std(mm_vals)) if len(mm_vals) > 1 else 0.0

    def cls(v):
        return 'A' if v < 1/6 else 'B' if v < 1/3 else 'C' if v < 1 else 'D'

    return {
        'dname': dname, 'gas': s['gas'], 'property': s.get('property_type', ''),
        'file': s.get('file', ''), 'N': N,
        'saved_mm': saved_mm, 'saved_deg': list(saved_deg), 'saved_class': cls(saved_mm),
        'bestofk_mm': mm_bestofk, 'bestofk_deg': [list(p['best_deg']) for p in per_seed],
        'mm_mean_across_seeds': mm_mean, 'mm_std_across_seeds': mm_std,
        'bestofk_class': cls(mm_bestofk),
        'class_changed': cls(mm_bestofk) != cls(saved_mm),
        'per_seed': per_seed,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None, help='only run this dataset directory')
    ap.add_argument('--seeds', default='42,43,44,45,46')
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(',')]

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"OUT_DIR = {OUT_DIR}", flush=True)
    print(f"seeds = {seeds}, N_RESTARTS = {N_RESTARTS}", flush=True)

    dnames = sorted(os.listdir(LIT_DIR))
    dnames = [d for d in dnames if os.path.isdir(os.path.join(LIT_DIR, d))
              and os.path.exists(os.path.join(LIT_DIR, d, 'summary.json'))]
    if args.only:
        dnames = [d for d in dnames if args.only in d]

    results = []
    for dname in dnames:
        print(f"\n=== {dname} ===", flush=True)
        r = run_dataset(dname, seeds)
        results.append(r)
        if 'error' in r:
            print(f"  {r['error']}", flush=True)
            continue
        print(f"  N={r['N']}  saved MM={r['saved_mm']:.4f} @ deg{r['saved_deg']} [{r['saved_class']}]", flush=True)
        for p in r['per_seed']:
            print(f"    seed={p['seed']}: best={p['best_mm']:.4f} @ deg{p['best_deg']}  "
                  f"mm@saved_deg={p['mm_at_saved']:.4f}", flush=True)
        print(f"  best-of-K = {r['bestofk_mm']:.4f} [{r['bestofk_class']}]  "
              f"mean={r['mm_mean_across_seeds']:.4f} ± {r['mm_std_across_seeds']:.4f}  "
              f"class_changed={r['class_changed']}", flush=True)

    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'date': DATE, 'seeds': seeds, 'n_restarts': N_RESTARTS,
                   'results': results}, f, indent=2, ensure_ascii=False)

    # Human-readable summary
    lines = []
    lines.append(f"# Seed re-run: best-of-{len(seeds)} fixed seeds ({DATE})")
    lines.append("")
    lines.append(f"Stage-1 restarts per fit: {N_RESTARTS}")
    lines.append("")
    lines.append(f"{'Dataset':<32s} {'N':>4s} {'saved MM':>9s} {'bofK MM':>9s} {'mean±std':>14s} {'savedCls':>8s} {'bofKCls':>7s} {'chg?':>4s}")
    lines.append('-'*90)
    for r in results:
        if 'error' in r:
            lines.append(f"{r['dname']:<32s} {r['error']}")
            continue
        ms = f"{r['mm_mean_across_seeds']:.4f}±{r['mm_std_across_seeds']:.4f}"
        lines.append(f"{r['dname']:<32s} {r['N']:>4d} {r['saved_mm']:>9.4f} {r['bestofk_mm']:>9.4f} "
                     f"{ms:>14s} {r['saved_class']:>8s} {r['bestofk_class']:>7s} "
                     f"{'YES' if r['class_changed'] else '':>4s}")
    lines.append("")
    lines.append("## He4 C_rho (N=78) — previously untested, per-seed detail")
    for r in results:
        if r.get('dname') == 'He4_He4_C':
            for p in r['per_seed']:
                lines.append(f"  seed={p['seed']}: best={p['best_mm']:.4f} @ deg{p['best_deg']}, "
                             f"mm@saved_deg={p['mm_at_saved']:.4f}")
    with open(os.path.join(OUT_DIR, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print("\n\nWROTE:", os.path.join(OUT_DIR, 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
