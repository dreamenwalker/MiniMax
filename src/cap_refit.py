"""Refit with a degree cap of P + Q + 1 <= N // 2 across five fixed seeds.

For each affected dataset this produces the new winning (seed, deg, MM Emax),
the WLS best-of-K at the winning degree, the OLS-Rational baseline at the
winning degree (monomial basis), and saved MM coefficients.

Usage: python src/cap_refit.py [--only DNAME]
"""
import numpy as np
from scipy.optimize import least_squares, minimize
import json, os, sys, argparse
from datetime import date

# seed_refit_all wraps sys.stdout with a utf-8 TextIOWrapper on import; do not
# re-wrap it here (double-wrapping closes the buffer on Windows).
from seed_refit_all import (cheby_eval, fit_wls, do_mm, make_u,
                            load_csv_generic, resolve_csv, get_degrees, LIT_DIR)
from run_baseline_comparison import fit_ols_rational

BASE = os.path.dirname(os.path.abspath(__file__)) + '/..'
DATE = date.today().isoformat()
OUT_DIR = os.path.join(BASE, 'results', f'{DATE}_cap_refit')
SEEDS = [42, 43, 44, 45, 46]
N_RESTARTS = 3

AFFECTED = ['He3_He3_D', 'He3_He3_C_beita', 'He4_He4_C_beita', 'He4_He4_D',
            'Ne_NE20_C', 'Ar_Ar40_C', 'Kr_Kr_beita', 'Kr_Kr']


def cap_degrees(N):
    """Candidate (P,Q) grid under the hard cap P+Q+1 <= N//2."""
    cap = N // 2
    valid = [(p, q) for p, q in get_degrees(N) if (p + 1) + q <= cap]
    if valid:
        return sorted(valid, key=lambda d: -((d[0] + 1) + d[1]))
    cands = set()
    for p in range(2, 11):
        for q in range(2, 11):
            if (p + 1) + q <= cap:
                cands.add((p, q))
    return sorted(cands, key=lambda d: -((d[0] + 1) + d[1]))


def cls(v):
    return 'A' if v < 1/6 else 'B' if v < 1/3 else 'C' if v < 1 else 'D'


def run_dataset(dname, seeds):
    sf = os.path.join(LIT_DIR, dname, 'summary.json')
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    fpath = resolve_csv(s['file'], s['data_points'])
    if fpath is None:
        return {'dname': dname, 'error': 'CSV not found'}
    T, Y, u = load_csv_generic(fpath)
    N = len(T); Tmin, Tmax = T[0], T[-1]
    cap = N // 2
    u_map, _, _ = make_u('ln', T, Tmin, Tmax)
    degs = cap_degrees(N)

    records = {}   # (seed, nd, dd) -> {'wls','mm'}
    per_seed = []
    for seed in seeds:
        np.random.seed(seed)
        best_mm, best_deg, best_wls = np.inf, None, np.inf
        for nd, dd in degs:
            Nn = nd + 1
            try:
                tw, wls_e = fit_wls(u_map, Y, u, nd, dd, n_restarts=N_RESTARTS)
                tm, em = do_mm(tw, u_map, Y, u, Nn)
            except Exception as e:
                print(f"    seed={seed} deg=({nd},{dd}): FAILED ({e})", flush=True)
                continue
            records[(seed, nd, dd)] = {'wls': wls_e, 'mm': em}
            if em < best_mm:
                best_mm, best_deg, best_wls = em, (nd, dd), wls_e
        per_seed.append({'seed': seed, 'best_mm': best_mm,
                         'best_deg': list(best_deg), 'wls_at_best': best_wls})

    mm_bestofk = min(p['best_mm'] for p in per_seed)
    win = next(p for p in per_seed if p['best_mm'] == mm_bestofk)
    wdeg = tuple(win['best_deg'])
    nd, dd = wdeg
    wls_at_win = min(r['wls'] for (sd, d0, d1), r in records.items()
                     if sd in seeds and (d0, d1) == wdeg and r['wls'] < np.inf)

    # OLS-Rational (monomial) at the winning degree, deterministic seed
    np.random.seed(win['seed'])
    try:
        _, ols_emax = fit_ols_rational(T, Y, u, nd, dd, n_restarts=6)
    except Exception:
        ols_emax = np.inf

    params = (nd + 1) + dd
    return {
        'dname': dname, 'gas': s['gas'], 'property': s.get('property_type', ''),
        'file': s.get('file', ''), 'N': N, 'cap': cap,
        'candidates': [list(d) for d in degs], 'n_candidates': len(degs),
        'win_seed': win['seed'], 'win_deg': [nd, dd], 'params': params,
        'dof': N - params,
        'mm_bestofk': mm_bestofk, 'class': cls(mm_bestofk),
        'wls_bestofk_at_win': wls_at_win,
        'improvement_pct': (wls_at_win - mm_bestofk) / wls_at_win * 100.0,
        'ols_emax_at_win': ols_emax, 'ols_class': cls(ols_emax),
        'mm_mean_across_seeds': float(np.mean([p['best_mm'] for p in per_seed])),
        'mm_std_across_seeds': float(np.std([p['best_mm'] for p in per_seed])),
        'per_seed': per_seed,
    }


def save_coeffs(dname, win_seed, nd, dd):
    """Save MM coefficients at the winning (seed, deg) for paper use.

    The search uses a single global RNG stream per seed, so refitting a single
    (seed, deg) in isolation draws different random restarts and does NOT
    reproduce the reported best-of-K Emax (verified: Ar_Ar40_C 0.1285 vs 0.1692).
    Replay the full candidate-degree loop for the winning seed in the same order
    so the saved coefficients reproduce the reported Emax exactly.
    """
    sf = os.path.join(LIT_DIR, dname, 'summary.json')
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    fpath = resolve_csv(s['file'], s['data_points'])
    T, Y, u = load_csv_generic(fpath)
    u_map, _, _ = make_u('ln', T, T[0], T[-1])
    degs = cap_degrees(len(T))

    np.random.seed(win_seed)
    tm, em = None, None
    for d0, d1 in degs:
        Nn = d0 + 1
        tw, _ = fit_wls(u_map, Y, u, d0, d1, n_restarts=N_RESTARTS)
        tm_i, em_i = do_mm(tw, u_map, Y, u, Nn)
        if (d0, d1) == (nd, dd):
            tm, em = tm_i, em_i

    if tm is None:
        raise RuntimeError(f'{dname}: winning deg {(nd, dd)} not in candidate grid')

    pdir = os.path.join(OUT_DIR, dname)
    os.makedirs(pdir, exist_ok=True)
    json.dump({
        'transform': 'ln', 'function_form': 'cheby_rational',
        'T_min': float(T[0]), 'T_max': float(T[-1]),
        'num_deg': nd, 'den_deg': dd, 'seed': win_seed, 'n_restarts': N_RESTARTS,
        'mm_coefficients': {'p': [float(x) for x in tm[:nd + 1]],
                            'h': [float(x) for x in tm[nd + 1:]]},
        'mm_max_err_u': em, 'class': cls(em),
    }, open(os.path.join(pdir, 'parameters.json'), 'w', encoding='utf-8'), indent=2)
    return em


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default=None)
    ap.add_argument('--coeffs-only', action='store_true',
                    help='re-save coefficients from existing summary.json (no re-search)')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"OUT_DIR = {OUT_DIR}", flush=True)
    print(f"seeds = {SEEDS}, N_RESTARTS = {N_RESTARTS}", flush=True)

    if args.coeffs_only:
        with open(os.path.join(OUT_DIR, 'summary.json'), 'r', encoding='utf-8') as f:
            prior = json.load(f)
        print("\n--- re-saving coefficients (replay winning seed loop) ---", flush=True)
        for r in prior['results']:
            if 'error' in r:
                continue
            nd, dd = r['win_deg']
            em = save_coeffs(r['dname'], r['win_seed'], nd, dd)
            print(f"  {r['dname']}: coeffs saved, Emax={em:.4f} (target {r['mm_bestofk']:.4f})", flush=True)
        return

    dnames = [d for d in AFFECTED if not args.only or args.only in d]

    results = []
    for dname in dnames:
        print(f"\n=== {dname} ===", flush=True)
        r = run_dataset(dname, SEEDS)
        results.append(r)
        if 'error' in r:
            print(f"  {r['error']}", flush=True)
            continue
        print(f"  N={r['N']} cap={r['cap']} candidates={r['n_candidates']}", flush=True)
        print(f"  win seed={r['win_seed']} deg={r['win_deg']} params={r['params']} dof={r['dof']}", flush=True)
        print(f"  MM best-of-K = {r['mm_bestofk']:.4f} [{r['class']}]  "
              f"WLS@win = {r['wls_bestofk_at_win']:.4f}  imp = {r['improvement_pct']:.2f}%  "
              f"OLS@win = {r['ols_emax_at_win']:.4f}", flush=True)
        print(f"  mean±std = {r['mm_mean_across_seeds']:.4f}±{r['mm_std_across_seeds']:.4f}", flush=True)

    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'date': DATE, 'seeds': SEEDS, 'n_restarts': N_RESTARTS,
                   'criterion': 'P+Q+1 <= N//2', 'results': results},
                  f, indent=2, ensure_ascii=False)
    print("\nWROTE:", os.path.join(OUT_DIR, 'summary.json'), flush=True)

    # Save coefficients for the paper (reuse per_seed winning config)
    print("\n--- saving coefficients ---", flush=True)
    for r in results:
        if 'error' in r:
            continue
        nd, dd = r['win_deg']
        em = save_coeffs(r['dname'], r['win_seed'], nd, dd)
        print(f"  {r['dname']}: coeffs saved, Emax={em:.4f}", flush=True)


if __name__ == '__main__':
    main()
