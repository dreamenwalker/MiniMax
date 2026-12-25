"""
Comprehensive method comparison: our MM vs all published methods.
Combines: our own H&G/Binosi calculations + published values from reference studies.
"""
import numpy as np
import json, os, glob

BASE = os.path.dirname(__file__) + '/..'

# Load our MM results from main experiment
lit_dirs = sorted(glob.glob(f'{BASE}/results/*_all_gases_literature'))
lit_dir = lit_dirs[-1]

def get_mm_emax(dname):
    sf = os.path.join(lit_dir, dname, 'summary.json')
    if not os.path.exists(sf):
        return None
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    return s['best']['mm_max_err_u']

# Load our H&G comparison results
hg_file = f'{BASE}/results/hg_comparison/hg_comparison.json'
with open(hg_file, 'r') as f:
    hg_results = json.load(f)

# Load our Binosi comparison results
binosi_file = f'{BASE}/results/binosi_comparison/binosi_comparison.json'
with open(binosi_file, 'r') as f:
    binosi_results = json.load(f)

# ============================================================
# Published comparison values from reference studies
# ============================================================
# Reference values for the weighted least-squares comparison.
# Source: Harvey & Garberoglio (2025) Metrologia 62 055001
PUBLISHED = {
    # Reference study's own rational function results (WLS, not MM)
    'reference_rational': {
        'He4_B':  0.08,   # Fig 5, their own |r|max for He-4 Bρ
        'He4_C':  1.33,   # Fig 6, their own for He-4 Cρ
        'He3_B':  0.08,   # Fig 12, their own for He-3 Bρ
        'He3_C':  1.01,   # Fig 13, their own for He-3 Cρ
        'He4_Ceps': 0.505, # Fig 9, their own for He-4 Cε
        'He4_Beps': 0.02,  # Fig 8, their own for He-4 Bε
        'He3_Beps': 0.035, # Fig 15, their own for He-3 Bε
        'He3_Ceps': 0.27,  # Fig 16, their own for He-3 Cε
        'He4_D':    0.18,  # Fig 7, their own for He-4 Dρ
        'He3_D':    0.26,  # Fig 14, their own for He-3 Dρ
        'He4_beta_a': 0.126,  # Fig 10
        'He3_beta_a': 0.128,  # Fig 17
        'He4_RTgamma': 0.106, # Fig 11
        'He3_RTgamma': 0.05,  # Fig 18
        'Ne_B':      0.137, # Fig 19
        'Ne_beta_a': 0.118, # Fig 19
        'Ne_Ceps':   1.25,  # Fig 19
        'Ar_B':      0.25,  # Fig 20
        'Ar_beta_a': 0.26,  # Fig 20
        'Ar_Beps':   0.005, # Fig 20
        'Ar_Ceps':   0.16,  # Fig 20
        'Kr_B':      0.07,  # Fig 21
        'Kr_C':      0.07,  # Fig 21
        'Kr_beta_a': 0.07,  # Fig 21
        'Kr_Beps':   0.03,  # Fig 21
    },
    # Zhang et al. (2025) values as reported by reference study
    'zhang2025': {
        'He4_B': 0.59,  # reference study Fig 5
        'He4_C': 1.77,  # reference study Fig 6
    },
    # Garberoglio et al. (2024) Cε equation as reported by reference study
    'garberoglio2024_ceps_eq': {
        'He4_Ceps': 0.95,  # reference study Fig 9
    },
    # Gokul et al. (2021) βa equation - from H&G Fig 6
    # H&G reports it's adequate above 10K but poor below 5K
    'gokul2021': {
        'He4_beta_a_verdict': 'Adequate above 10 K; errors exceed 100 below 2 K (H&G 2025 Fig 6)',
    },
}

# ============================================================
# Build comprehensive comparison
# ============================================================
print("=" * 100)
print("COMPREHENSIVE METHOD COMPARISON")
print("=" * 100)

# Map our dataset names to comparison keys
COMPARISON = [
    # (our_dataset, our_key, pub_key, description)
    ('He3_He3_B', 'He3_B', 'He3 Bρ (density, 2nd)'),
    ('He4_He4_B', 'He4_B', 'He4 Bρ (density, 2nd)'),
    ('He3_He3_C', 'He3_C', 'He3 Cρ (density, 3rd)'),
    ('He4_He4_C', 'He4_C', 'He4 Cρ (density, 3rd)'),
]

print(f"\n{'Dataset':<30} {'Our MM':>10} {'Ref. WLS':>10} {'Binosi':>10} {'H&G':>10} {'Zhang':>10}")
print("-" * 85)

for dname, key, desc in COMPARISON:
    mm = get_mm_emax(dname)

    # Get H&G value
    hg_val = None
    for r in hg_results:
        if key.startswith('He3') and 'He3' in r['dataset'] and key.endswith('B') == ('B' in r['dataset'].split('_')[-1]):
            hg_val = r.get('hg_emax')
        elif key.startswith('He4') and 'He4' in r['dataset'] and key.endswith('B') == ('B' in r['dataset'].split('_')[-1]):
            hg_val = r.get('hg_emax')

    # Get Binosi value
    binosi_val = None
    for r in binosi_results:
        rkey = r['dataset']
        if key == 'He3_B' and rkey == 'He3_B': binosi_val = r['binosi_emax']
        if key == 'He4_B' and rkey == 'He4_B': binosi_val = r['binosi_emax']
        if key == 'He3_C' and rkey == 'He3_C': binosi_val = r['binosi_emax']
        if key == 'He4_C' and rkey == 'He4_C': binosi_val = r['binosi_emax']

    # Published values
    ref_wls = PUBLISHED['reference_rational'].get(key, None)
    zhang = PUBLISHED['zhang2025'].get(key, None)

    mm_s = f"{mm:.4f}" if mm else "---"
    ref_wls_s = f"{ref_wls:.4f}" if ref_wls else "---"
    binosi_s = f"{binosi_val:.4f}" if binosi_val else "---"
    hg_s = f"{hg_val:.4f}" if hg_val else "---"
    zhang_s = f"{zhang:.4f}" if zhang else "---"

    print(f"{desc:<30} {mm_s:>10} {ref_wls_s:>10} {binosi_s:>10} {hg_s:>10} {zhang_s:>10}")

print()
print("Notes:")
print("- Ref. WLS: reference study's weighted least-squares rational function (no minimax)")
print("- Binosi: power-law correlation F(T) = sum a_k/(T/100)^b_k (Binosi et al. 2024)")
print("- H&G: phase-shift direct computation (Harvey & Garberoglio 2025)")
print("- Zhang: equation from Zhang et al. (2025) as evaluated by reference study")
print("- Our MM: Chebyshev rational + Nelder-Mead minimax (this work)")

# ============================================================
# Extended comparison for paper
# ============================================================
print("\n" + "=" * 100)
print("EXTENDED COMPARISON (for paper tables)")
print("=" * 100)

# Build rows for paper table
table_rows = []

for dname, key, desc in COMPARISON:
    mm = get_mm_emax(dname)

    binosi_val = None
    for r in binosi_results:
        if r['dataset'] == key: binosi_val = r['binosi_emax']

    hg_val = None
    for r in hg_results:
        rkey_short = r['dataset'].replace('_', '')
        k_short = key.replace('_', '')
        if k_short in rkey_short:
            hg_val = r.get('hg_emax', r.get('hg_max_err_u'))

    ref_wls = PUBLISHED['reference_rational'].get(key, None)
    zhang = PUBLISHED['zhang2025'].get(key, None)

    table_rows.append({
        'dataset': desc,
        'mm': mm,
        'reference_wls': ref_wls,
        'binosi': binosi_val,
        'hg': hg_val,
        'zhang': zhang,
    })

# Print comprehensive comparison
print(f"\n{'Dataset':<30} {'Our MM':>10} {'Ref. WLS':>10} {'Binosi':>10} {'H&G PS':>10} {'Zhang':>10} {'MM vs best':>12}")
print("-" * 95)
for row in table_rows:
    vals = [v for v in [row['mm'], row['reference_wls'], row['binosi'], row['hg'], row['zhang']] if v is not None]
    best_other = min(vals[1:]) if len(vals) > 1 else None
    ratio = f"{best_other/row['mm']:.1f}x" if best_other and row['mm'] and row['mm'] > 0 else "---"

    mm_s = f"{row['mm']:.4f}" if row['mm'] else "---"
    ref_wls_s = f"{row['reference_wls']:.3f}" if row['reference_wls'] else "---"
    binosi_s = f"{row['binosi']:.3f}" if row['binosi'] else "---"
    hg_s = f"{row['hg']:.3f}" if row['hg'] else "---"
    zhang_s = f"{row['zhang']:.3f}" if row['zhang'] else "---"

    print(f"{row['dataset']:<30} {mm_s:>10} {ref_wls_s:>10} {binosi_s:>10} {hg_s:>10} {zhang_s:>10} {ratio:>12}")

# Save to JSON
out_dir = os.path.join(BASE, 'results', 'full_method_comparison')
os.makedirs(out_dir, exist_ok=True)
output = {
    'description': 'Comprehensive method comparison for virial coefficient modeling',
    'our_method': 'Chebyshev rational + Nelder-Mead minimax',
    'comparison_methods': {
        'reference_rational': 'Reference study WLS rational function (no minimax)',
        'binosi2024': 'Power-law correlation F(T)=sum a_k/(T/100)^b_k (Binosi et al. 2024 JCP)',
        'hg2025': 'Phase-shift direct computation (Harvey & Garberoglio 2025 Metrologia)',
        'zhang2025': 'Equation from Zhang et al. 2025 as evaluated by reference study',
        'garberoglio2024_ceps': 'Garberoglio et al. 2024 Cε fitting equation',
        'gokul2021': 'Gokul et al. 2021 βa smoothing equation',
    },
    'results': table_rows,
    'published_only': PUBLISHED,
}
with open(os.path.join(out_dir, 'full_comparison.json'), 'w') as f:
    json.dump(output, f, indent=2, ensure_ascii=False)
print(f"\nSaved to {out_dir}/full_comparison.json")
