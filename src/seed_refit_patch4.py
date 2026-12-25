"""
Patch re-run of the 4 datasets whose results/2026-07-15_all_gases_literature
summary.json 'file' field is GBK-mojibake, so resolve_csv (basename matching)
failed. We override the CSV resolution with the explicit on-disk path for each
of the 4 datasets, then run the identical best-of-K fixed-seed WLS+MM pipeline
as seed_refit_all.py so the results are directly comparable.

Usage:
  python src/seed_refit_patch4.py [--seeds 42,43,44,45,46]
"""
import numpy as np
import json, os, sys, argparse
from datetime import date

import seed_refit_all as S

BASE = os.path.dirname(os.path.abspath(__file__)) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')
DATE = date.today().isoformat()
OUT_DIR = os.path.join(BASE, 'results', f'{DATE}_seed_refit_patch4')

# LIT dir -> actual CSV path (the 'file' field in summary.json is mojibake)
CSV_OVERRIDE = {
    'He3_He3_beta_a': os.path.join('He3', 'acoustic', 'second_acoustic', 'He3_beta_a.csv'),
    'He4_He4_beta_a': os.path.join('He4', 'acoustic', 'second_acoustic', 'He4_beta_a.csv'),
    'Ne_natural': os.path.join('Ne', 'density', 'second_density', 'natural.csv'),
    'Ne_natural_beta_a': os.path.join('Ne', 'acoustic', 'natural_beta_a.csv'),
}


def cls(v):
    return 'A' if v < 1/6 else 'B' if v < 1/3 else 'C' if v < 1 else 'D'


def run_with_override(dname, seeds, csv_rel):
    orig = S.resolve_csv
    S.resolve_csv = lambda ref, N: os.path.join(DATA_ROOT, csv_rel)
    try:
        return S.run_dataset(dname, seeds)
    finally:
        S.resolve_csv = orig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='42,43,44,45,46')
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(',')]

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"OUT_DIR = {OUT_DIR}", flush=True)
    print(f"seeds = {seeds}, N_RESTARTS = {S.N_RESTARTS}", flush=True)

    results = []
    for dname, csv_rel in CSV_OVERRIDE.items():
        print(f"\n=== {dname} ===", flush=True)
        r = run_with_override(dname, seeds, csv_rel)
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
        json.dump({'date': DATE, 'seeds': seeds, 'n_restarts': S.N_RESTARTS,
                   'csv_override': {k: v.replace('\\', '/') for k, v in CSV_OVERRIDE.items()},
                   'results': results}, f, indent=2, ensure_ascii=False)

    lines = [f"# Patch re-run: 4 mojibake datasets, best-of-{len(seeds)} fixed seeds ({DATE})",
             "",
             f"Stage-1 restarts per fit: {S.N_RESTARTS} (production code value)",
             ""]
    lines.append(f"{'Dataset':<26s} {'N':>4s} {'saved MM':>9s} {'bofK MM':>9s} {'mean±std':>14s} {'savedCls':>8s} {'bofKCls':>7s} {'chg?':>4s}")
    lines.append('-'*88)
    for r in results:
        if 'error' in r:
            lines.append(f"{r['dname']:<26s} {r['error']}")
            continue
        ms = f"{r['mm_mean_across_seeds']:.4f}±{r['mm_std_across_seeds']:.4f}"
        lines.append(f"{r['dname']:<26s} {r['N']:>4d} {r['saved_mm']:>9.4f} {r['bestofk_mm']:>9.4f} "
                     f"{ms:>14s} {r['saved_class']:>8s} {r['bestofk_class']:>7s} "
                     f"{'YES' if r['class_changed'] else '':>4s}")
    lines.append("")
    lines.append("## Per-seed detail")
    for r in results:
        if 'error' in r:
            continue
        lines.append(f"  {r['dname']} (N={r['N']}, saved deg {r['saved_deg']}):")
        for p in r['per_seed']:
            lines.append(f"    seed={p['seed']}: best={p['best_mm']:.4f} @ deg{p['best_deg']}, "
                         f"mm@saved_deg={p['mm_at_saved']}")
    with open(os.path.join(OUT_DIR, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print("\n\nWROTE:", os.path.join(OUT_DIR, 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
