"""
Batch WLS+MM fitting for ALL gas/property data files in the literature data directory.
"""
import numpy as np
from scipy.optimize import least_squares, minimize
import matplotlib.pyplot as plt
import json, os, glob
from datetime import date

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 9,
    'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
})

BASE = os.path.dirname(__file__) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')
DATE = date.today().isoformat()
EXP_NAME = "all_gases_literature"
OUT_DIR = os.path.join(BASE, 'results', f'{DATE}_{EXP_NAME}')

def cheby_eval(c, x):
    x = np.asarray(x, float); n = len(c)
    if n==0: return np.zeros_like(x)
    if n==1: return np.full_like(x, c[0])
    v = np.full_like(x, c[0])
    if n>=2: v = v + c[1]*x
    if n>2:
        a,b = np.ones_like(x), x
        for k in range(2,n):
            d = 2*x*b - a; v = v + c[k]*d; a,b = b,d
    return v

def cheby_basis(x, d):
    x = np.atleast_1d(x).flatten(); N = len(x)
    B = np.zeros((N,d+1))
    if d>=0: B[:,0]=1
    if d>=1: B[:,1]=x
    for k in range(2,d+1): B[:,k] = 2*x*B[:,k-1] - B[:,k-2]
    return B

def fit_wls(u, y, uy, nd, dd, n_restarts=5):
    Nn = nd+1
    def rw(t, uv, yv, uyv):
        p=t[:Nn]; h=t[Nn:]
        n=cheby_eval(p,uv); d=1+cheby_eval(np.concatenate([[0.],h]),uv)
        return (n/d - yv)/uyv
    bc, bx = np.inf, None
    for _ in range(n_restarts):
        B = cheby_basis(u, nd)
        p0 = np.linalg.lstsq(B, y, rcond=None)[0].flatten()
        h0 = np.random.randn(dd)*0.02
        t0 = np.concatenate([p0, h0])
        try:
            r = least_squares(rw, t0, args=(u,y,uy), method='trf', loss='huber',
                              f_scale=0.5, max_nfev=1000, xtol=1e-10)
            r = least_squares(rw, r.x, args=(u,y,uy), method='trf', loss='linear',
                              max_nfev=1000, xtol=1e-12)
            cost = np.max(np.abs(rw(r.x, u, y, uy)))
            if cost < bc: bc, bx = cost, r.x
        except: pass
    return bx, bc

def do_mm(tw, u, y, uy, Nn):
    def m(t,uv):
        p=t[:Nn]; h=t[Nn:]
        n=cheby_eval(p,uv); d=1+cheby_eval(np.concatenate([[0.],h]),uv)
        return n/d
    def obj(t): return np.max(np.abs(m(t,u)-y)/uy)
    r = minimize(obj, tw, method='Nelder-Mead',
                 options={'maxiter':2000,'xatol':1e-8,'fatol':1e-8,'adaptive':True})
    return r.x, np.max(np.abs(m(r.x,u)-y)/uy)

def make_u(xf, Tv, Tmin, Tmax):
    if xf=='ln': xr=np.log(Tv); xmin=np.log(Tmin); xmax=np.log(Tmax)
    elif xf=='raw': xr=Tv.copy(); xmin=Tmin; xmax=Tmax
    elif xf=='asinh': xr=np.arcsinh(np.log(Tv)); xmin=np.arcsinh(np.log(Tmin)); xmax=np.arcsinh(np.log(Tmax))
    return 2*(xr-xmin)/(xmax-xmin) - 1, xmin, xmax

def load_csv_generic(path):
    """Load any 3-column CSV: T, value, uncertainty."""
    for enc in ['utf-8-sig', 'utf-8', 'gbk', 'latin-1']:
        try:
            data = np.genfromtxt(path, delimiter=',', skip_header=1, encoding=enc, usecols=(0,1,2))
            if len(data) > 0 and not np.all(np.isnan(data[:,0])):
                break
        except: continue
    data = data[~np.isnan(data[:,0])]
    return data[:,0], data[:,1], data[:,2]

# Default degree configs (scaled by data size)
def get_degrees(N):
    if N < 20:   return [(6,4),(8,6)]
    if N < 40:   return [(8,6),(10,8),(12,10)]
    if N < 60:   return [(10,8),(12,10),(14,12)]
    return [(12,10),(14,12),(14,14),(16,16)]

# ============================================================
# Find all files
# ============================================================
files = sorted(glob.glob(os.path.join(DATA_ROOT, '**', '*.csv'), recursive=True))
print(f"Found {len(files)} data files\n")

all_summaries = []

for fpath in files:
    # Derive gas + property from path
    rel = fpath.replace(DATA_ROOT + os.sep, '')
    parts = rel.replace('\\', '/').split('/')
    fname = os.path.splitext(parts[-1])[0]
    gas_label = parts[0] if len(parts) > 1 else fname.split('_')[0]

    # Property type from path structure
    prop_type = parts[1] if len(parts) > 2 else 'unknown'
    prop_tag = fname[:30]

    print(f"{'='*60}")
    print(f"  {gas_label} | {prop_type} | {fname}")

    T_ref, y_ref, u_ref = load_csv_generic(fpath)
    N = len(T_ref)
    T_min, T_max = T_ref[0], T_ref[-1]
    print(f"  {N} pts, T ∈ [{T_min:.2f}, {T_max:.2f}], y ∈ [{y_ref[0]:.4g}, {y_ref[-1]:.4g}]")

    if N < 8:
        print(f"  SKIP: too few points ({N})")
        continue

    # Output directory
    safe_name = f"{gas_label}_{prop_tag}".replace(' ', '_').replace('/', '_')[:50]
    out_dir = os.path.join(OUT_DIR, safe_name)
    os.makedirs(out_dir, exist_ok=True)

    # Try degree combos with ln transform (safest default)
    degs = get_degrees(N)
    best_result = None
    best_mm_err = np.inf

    for nd, dd in degs:
        try:
            u_map, tmin, tmax = make_u('ln', T_ref, T_min, T_max)
            Nn = nd + 1

            tw, _ = fit_wls(u_map, y_ref, u_ref, nd, dd, n_restarts=3)
            yw = cheby_eval(tw[:Nn], u_map)/(1+cheby_eval(np.concatenate([[0.],tw[Nn:]]), u_map))
            ew = np.max(np.abs(yw - y_ref)/u_ref)

            tm, em = do_mm(tw, u_map, y_ref, u_ref, Nn)
            ym = cheby_eval(tm[:Nn], u_map)/(1+cheby_eval(np.concatenate([[0.],tm[Nn:]]), u_map))
            em_val = np.max(np.abs(ym - y_ref)/u_ref)
            em_mean = np.mean(np.abs(ym - y_ref)/u_ref)
            imp = (ew - em_val)/ew*100

            n_params = Nn + dd
            v = "++" if em_val<1/6 else "+" if em_val<1/3 else "o" if em_val<1 else "x"
            print(f"    ln nd={nd:2d} dd={dd:2d} ({n_params:2d}p): WLS={ew:.4f} MM={em_val:.4f} imp={imp:+.1f}% {v}")

            if em_val < best_mm_err:
                best_mm_err = em_val
                best_result = {
                    'transform': 'ln', 'num_deg': nd, 'den_deg': dd, 'n_params': n_params,
                    'wls_max_err_u': float(ew), 'mm_max_err_u': float(em_val),
                    'mm_mean_err_u': float(em_mean), 'improvement_pct': float(imp),
                    'mm_p': [float(v) for v in tm[:Nn]],
                    'mm_h': [float(v) for v in tm[Nn:]],
                    'wls_p': [float(v) for v in tw[:Nn]],
                    'wls_h': [float(v) for v in tw[Nn:]],
                    'T_min': float(T_min), 'T_max': float(T_max),
                }
                # Also save WLS as fallback
                best_result['mm_yfit'] = [float(v) for v in ym.tolist()]
                best_result['y_ref'] = [float(v) for v in y_ref.tolist()]
                best_result['u_ref'] = [float(v) for v in u_ref.tolist()]
                best_result['T_ref'] = [float(v) for v in T_ref.tolist()]
        except Exception as e:
            print(f"    ln nd={nd:2d} dd={dd:2d}: FAILED ({e})")

    if best_result is None:
        print(f"  NO SUCCESSFUL FIT")
        continue

    v_final = "++ VeryGood" if best_mm_err<1/6 else "+ Good" if best_mm_err<1/3 else "o OK" if best_mm_err<1 else "x FAIL"
    print(f"  BEST: ln nd={best_result['num_deg']} dd={best_result['den_deg']} MM={best_mm_err:.4f} {v_final}")

    # Save records
    summary = {
        'file': rel, 'gas': gas_label, 'property_type': prop_type,
        'data_points': N, 'T_range': [float(T_min), float(T_max)],
        'y_range': [float(y_ref[0]), float(y_ref[-1])],
        'metric': 'max|(y_fit - y_ref) / u_ref|',
        'best': {k: v for k, v in best_result.items() if k not in ('mm_p','mm_h','wls_p','wls_h','mm_yfit','y_ref','u_ref','T_ref')},
    }
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    params = {
        'transform': 'ln',
        'function_form': 'y = cheby(p, u) / (1 + cheby(h, u))',
        'u_formula': 'u = 2*(lnT - ln(T_min))/(ln(T_max) - ln(T_min)) - 1',
        'T_min': best_result['T_min'], 'T_max': best_result['T_max'],
        'num_deg': best_result['num_deg'], 'den_deg': best_result['den_deg'],
        'mm_coefficients': {'p': best_result['mm_p'], 'h': best_result['mm_h']},
        'wls_coefficients': {'p': best_result['wls_p'], 'h': best_result['wls_h']},
    }
    with open(os.path.join(out_dir, 'parameters.json'), 'w') as f:
        json.dump(params, f, indent=2, ensure_ascii=False)

    # Quick diagnostic plot
    T_dense = np.logspace(np.log10(T_min), np.log10(T_max), 500)
    u_dense, _, _ = make_u('ln', T_dense, T_min, T_max)
    Nn = best_result['num_deg'] + 1
    th_mm = np.concatenate([best_result['mm_p'], best_result['mm_h']])
    y_dense = cheby_eval(th_mm[:Nn], u_dense)/(1+cheby_eval(np.concatenate([[0.],th_mm[Nn:]]), u_dense))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    ax1.loglog(T_ref, np.abs(y_ref), 'ko', ms=2.5, label='Data')
    ax1.loglog(T_dense, np.abs(y_dense), '-', color='#2166ac', lw=1.3, label='MM fit')
    ax1.set_xlabel('T (K)'); ax1.set_ylabel(r'$|y|$')
    ax1.set_title(f'{gas_label} {prop_tag[:30]}\nMM max|err/u|={best_mm_err:.4f}')
    ax1.legend(fontsize=7); ax1.grid(True, alpha=0.2)

    ym = np.array(best_result['mm_yfit'])
    errs = np.abs(ym - y_ref)/u_ref
    ax2.fill_between([0.5, 5000], 0, 1/6, alpha=0.1, color='#4daf4a', ec='none')
    ax2.fill_between([0.5, 5000], 1/6, 1/3, alpha=0.07, color='#ff7f00', ec='none')
    ax2.axhline(y=1.0, color='gray', ls='--', lw=0.7)
    ax2.axhline(y=1/3, color='#4daf4a', ls='--', lw=0.6)
    ax2.semilogx(T_ref, errs, 'o', color='#2166ac', ms=3)
    ax2.set_xlabel('T (K)'); ax2.set_ylabel(r'$|y_{fit}-y_{ref}|/u_{ref}$')
    ax2.set_title(f'Error  max={best_mm_err:.4f}  mean={np.mean(errs):.4f}')
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'plot_fit.png'), dpi=150)
    plt.close()

    all_summaries.append({
        'gas': gas_label, 'property': prop_tag[:30],
        'N': N, 'T_range': f'{T_min:.1f}-{T_max:.0f}K',
        'best_nd': best_result['num_deg'], 'best_dd': best_result['den_deg'],
        'max_err_u': best_mm_err,
        'verdict': v_final,
    })

# ============================================================
# Grand summary
# ============================================================
print(f"\n\n{'='*80}")
print("GRAND SUMMARY — All Gases")
print(f"{'='*80}")
print(f"{'Gas':>6s} {'Property':<35s} {'N':>4s} {'T range':>14s} {'nd/dd':>7s} {'max|err/u|':>12s} {'Verdict':>12s}")
print('-'*80)
for s in all_summaries:
    print(f"{s['gas']:>6s} {s['property']:<35s} {s['N']:4d} {s['T_range']:>14s} "
          f"{s['best_nd']}/{s['best_dd']:<3d} {s['max_err_u']:12.4f} {s['verdict']:>12s}")

# Count verdicts
vv = sum(1 for s in all_summaries if s['verdict'].startswith('++'))
vg = sum(1 for s in all_summaries if s['verdict'].startswith('+'))
vo = sum(1 for s in all_summaries if s['verdict'].startswith('o'))
vf = sum(1 for s in all_summaries if s['verdict'].startswith('x'))
print(f"\n  VeryGood: {vv}  Good: {vg}  OK: {vo}  Fail: {vf}  Total: {len(all_summaries)}")
