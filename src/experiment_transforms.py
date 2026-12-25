"""
Full experiment: WLS and MM on ln/raw/asinh transforms for He-3 and He-4.
Records the results for each transform.
"""
import numpy as np
from scipy.optimize import least_squares, minimize
import matplotlib.pyplot as plt
import json, os, sys
from datetime import date

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9,
    'axes.labelsize': 10, 'axes.titlesize': 10.5,
    'figure.dpi': 180, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
})

BASE = os.path.dirname(__file__) + '/..'
DATE = date.today().isoformat()
EXP_NAME = "transform_wls_mm"

# ---- Chebyshev ----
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

def fit_wls(u, y, uy, nd, dd, n_restarts=8):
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
                              f_scale=0.5, max_nfev=1200, xtol=1e-10)
            r = least_squares(rw, r.x, args=(u,y,uy), method='trf', loss='linear',
                              max_nfev=1200, xtol=1e-12)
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
                 options={'maxiter':3000,'xatol':1e-10,'fatol':1e-10,'adaptive':True})
    return r.x, np.max(np.abs(m(r.x,u)-y)/uy)

# ---- Transforms ----
def make_u(xf, Tv, Tmin=0.5, Tmax=3000):
    if xf=='ln':
        xr=np.log(Tv); xmin,xmax=np.log(Tmin),np.log(Tmax)
    elif xf=='raw':
        xr=Tv.copy(); xmin,xmax=Tmin,Tmax
    elif xf=='asinh':
        xr=np.arcsinh(np.log(Tv))
        xmin=np.arcsinh(np.log(Tmin)); xmax=np.arcsinh(np.log(Tmax))
    xr = np.asarray(xr, float)
    xmin, xmax = float(xmin), float(xmax)
    return 2*(xr-xmin)/(xmax-xmin) - 1, xmin, xmax

def load_csv(path, cols):
    data = np.genfromtxt(path, delimiter=',', skip_header=1, encoding='utf-8', usecols=cols)
    return data[~np.isnan(data[:,0])]

colors = {'ln':'#2166ac', 'raw':'#b2182b', 'asinh':'#4daf4a'}
xlabels = {'ln':'ln T', 'raw':'T', 'asinh':'asinh(ln T)'}

# ============================================================
def run_experiment(gas, T_ref, C_ref, uC_ref, cfgs):
    """Run WLS+MM on all transforms. Return results dict."""
    T_dense = np.logspace(np.log10(T_ref[0]), np.log10(T_ref[-1]), 500)
    results = []

    for xf in ['ln', 'raw', 'asinh']:
        nd, dd = cfgs[xf]
        u_map, xmin, xmax = make_u(xf, T_ref)
        Nn = nd + 1

        # Evaluate data on dense grid in transformed space
        x_dense = np.linspace(xmin, xmax, 500)
        u_dense = 2*(x_dense - xmin)/(xmax - xmin) - 1

        # ---- WLS ----
        print(f"  {gas} {xf}: WLS nd={nd} dd={dd} ...")
        tw, ew_val = fit_wls(u_map, C_ref, uC_ref, nd, dd, n_restarts=8)
        yw_pts = cheby_eval(tw[:Nn], u_map)/(1+cheby_eval(np.concatenate([[0.],tw[Nn:]]), u_map))
        ew_rel = np.max(np.abs(yw_pts - C_ref)/uC_ref)
        ew_mean = np.mean(np.abs(yw_pts - C_ref)/uC_ref)

        # ---- MM ----
        print(f"  {gas} {xf}: MM ...")
        tm, em_val = do_mm(tw, u_map, C_ref, uC_ref, Nn)
        ym_pts = cheby_eval(tm[:Nn], u_map)/(1+cheby_eval(np.concatenate([[0.],tm[Nn:]]), u_map))
        em_rel = np.max(np.abs(ym_pts - C_ref)/uC_ref)
        em_mean = np.mean(np.abs(ym_pts - C_ref)/uC_ref)
        improvement = (ew_rel - em_rel)/ew_rel*100

        y_dense = cheby_eval(tm[:Nn], u_dense)/(1+cheby_eval(np.concatenate([[0.],tm[Nn:]]), u_dense))
        x_raw_dense = x_dense  # for plotting

        # Store
        pw = [float(v) for v in tw[:Nn]]
        hw = [float(v) for v in tw[Nn:]]
        pm = [float(v) for v in tm[:Nn]]
        hm = [float(v) for v in tm[Nn:]]

        rec = {
            "transform": xf, "num_deg": nd, "den_deg": dd, "n_params": Nn + dd,
            "T_min": float(T_ref[0]), "T_max": float(T_ref[-1]),
            "wls": {"p": pw, "h": hw, "max_err_u": float(ew_rel), "mean_err_u": float(ew_mean)},
            "mm":  {"p": pm, "h": hm, "max_err_u": float(em_rel), "mean_err_u": float(em_mean),
                    "improvement_vs_wls_pct": float(improvement)},
            "x_dense": [float(v) for v in x_dense.tolist()],
            "y_dense": [float(v) for v in y_dense.tolist()],
        }
        results.append(rec)
    return results


def make_plots(gas, T_ref, C_ref, uC_ref, results, out_dir):
    """Generate diagnostic plots."""
    T_dense = np.logspace(np.log10(T_ref[0]), np.log10(T_ref[-1]), 500)

    # ---- Plot 1: 3-panel transform comparison ----
    fig, axes = plt.subplots(2, 3, figsize=(17, 8))

    for j, rec in enumerate(results):
        xf = rec['transform']
        nd, dd = rec['num_deg'], rec['den_deg']
        Nn = nd + 1

        # Reconstruct fit from stored parameters
        u_map, xmin, xmax = make_u(xf, T_ref)
        x_dense = np.linspace(xmin, xmax, 500)
        u_dense = 2*(x_dense - xmin)/(xmax - xmin) - 1

        tm = np.concatenate([rec['mm']['p'], rec['mm']['h']])
        y_dense = cheby_eval(tm[:Nn], u_dense)/(1+cheby_eval(np.concatenate([[0.],tm[Nn:]]), u_dense))
        ym_pts = cheby_eval(tm[:Nn], u_map)/(1+cheby_eval(np.concatenate([[0.],tm[Nn:]]), u_map))
        errs = np.abs(ym_pts - C_ref)/uC_ref
        max_e = rec['mm']['max_err_u']

        # Row 1: fit in transformed space
        ax = axes[0, j]
        use_log_x = (xf == 'raw')
        use_log_y = (xf == 'ln')

        x_data, _, _ = make_u(xf, T_ref)

        if use_log_y:
            mask_neg = C_ref < 0
            mask_d_neg = y_dense < 0
            if not use_log_x:
                ax.set_yscale('log')
            if np.any(mask_neg):
                ax.plot(x_data[mask_neg], -C_ref[mask_neg], 'ko', ms=2.8, zorder=3, mfc='black')
            if np.any(~mask_neg):
                ax.plot(x_data[~mask_neg], C_ref[~mask_neg], 'ko', ms=2.8, zorder=3, mfc='white', mew=0.7)
            if np.any(mask_d_neg):
                ax.plot(x_dense[mask_d_neg], -y_dense[mask_d_neg], color=colors[xf], lw=1.4, zorder=2)
            if np.any(~mask_d_neg):
                ax.plot(x_dense[~mask_d_neg], y_dense[~mask_d_neg], color=colors[xf], lw=1.4, zorder=2)
            ylabel = r'$|C|$ (cm$^6$/mol$^2$)'
        else:
            if use_log_x:
                ax.set_xscale('log')
            ax.plot(x_data, C_ref, 'ko', ms=2.8, zorder=3)
            ax.plot(x_dense, y_dense, color=colors[xf], lw=1.4, zorder=2)
            ax.axhline(y=0, color='gray', ls=':', lw=0.7, alpha=0.5)
            ylabel = 'C (cm$^6$/mol$^2$)'

        ax.set_xlabel(xlabels[xf])
        ax.set_ylabel(ylabel)
        ax.set_title(f'{xf}  nd={nd} dd={dd}  MM max|err/u|={max_e:.4f}')
        ax.grid(True, alpha=0.2)

        # Row 2: normalized error
        ax = axes[1, j]
        ax.fill_between([0.5,3000], 0, 1/6, alpha=0.1, color='#4daf4a', ec='none')
        ax.fill_between([0.5,3000], 1/6, 1/3, alpha=0.07, color='#ff7f00', ec='none')
        ax.axhline(y=1.0, color='gray', ls='--', lw=0.7)
        ax.axhline(y=1/3, color='#4daf4a', ls='--', lw=0.6)
        ax.axhline(y=1/6, color='#ff7f00', ls='--', lw=0.6)
        ax.semilogx(T_ref, errs, 'o', color=colors[xf], ms=3.2, markeredgewidth=0)
        ax.set_xlabel('T (K)')
        ax.set_ylabel(r'$|C_{fit}-C_{ref}|/u_{ref}$')
        ax.set_title(f'Error  max={max_e:.4f}  mean={np.mean(errs):.4f}')
        ax.grid(True, alpha=0.2)
        ax.set_ylim(-0.15, 2.2)

    plt.suptitle(f'{gas} C(T) — WLS + Minimax on Three Transforms', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{out_dir}/plot_transform_comparison.png', dpi=200)
    plt.close()

    # ---- Plot 2: Best method per gas (in T-space, same style as 02_wls_baseline.png) ----
    best = min(results, key=lambda r: r['mm']['max_err_u'])
    rec = best; xf = rec['transform']; nd = rec['num_deg']; dd = rec['den_deg']
    Nn = nd + 1

    # Evaluate at T_dense (in K) for plotting in physical T-space
    _, _, _ = make_u(xf, T_ref)  # just to check
    u_T_dense = make_u(xf, T_dense)[0]
    tm = np.concatenate([rec['mm']['p'], rec['mm']['h']])
    y_T_dense = cheby_eval(tm[:Nn], u_T_dense)/(1+cheby_eval(np.concatenate([[0.],tm[Nn:]]), u_T_dense))

    # Evaluate at data points
    u_map, _, _ = make_u(xf, T_ref)
    ym_pts = cheby_eval(tm[:Nn], u_map)/(1+cheby_eval(np.concatenate([[0.],tm[Nn:]]), u_map))
    max_e = rec['mm']['max_err_u']
    errs = np.abs(ym_pts - C_ref)/uC_ref

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    mask_neg = C_ref < 0; mask_d_neg = y_T_dense < 0
    ax1.loglog(T_dense[mask_d_neg], -y_T_dense[mask_d_neg], color=colors[xf], lw=1.6, zorder=1)
    ax1.loglog(T_dense[~mask_d_neg], y_T_dense[~mask_d_neg], color=colors[xf], lw=1.6, zorder=1)
    ax1.loglog(T_ref[mask_neg], -C_ref[mask_neg], 'ko', ms=3, zorder=2, mfc='black')
    ax1.loglog(T_ref[~mask_neg], C_ref[~mask_neg], 'ko', ms=3, zorder=2, mfc='white', mew=0.7)
    ax1.set_xlabel('T (K)'); ax1.set_ylabel(r'$|C(T)|$ (cm$^6$/mol$^2$)')
    ax1.set_title(f'{gas} Best: {xf}  nd={nd} dd={dd}  max|err/u|={max_e:.4f}')
    ax1.grid(True, alpha=0.2)

    ax2.fill_between([0.5,3000], 0, 1/6, alpha=0.1, color='#4daf4a', ec='none')
    ax2.fill_between([0.5,3000], 1/6, 1/3, alpha=0.07, color='#ff7f00', ec='none')
    ax2.axhline(y=1.0, color='gray', ls='--', lw=0.7)
    ax2.axhline(y=1/3, color='#4daf4a', ls='--', lw=0.6)
    ax2.semilogx(T_ref, errs, 'o', color=colors[xf], ms=4, markeredgewidth=0)
    ax2.set_xlabel('T (K)'); ax2.set_ylabel(r'$|C_{fit}-C_{ref}|/u_{ref}$')
    ax2.set_title(f'Best method error  max={max_e:.4f}  mean={np.mean(errs):.4f}')
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(f'{out_dir}/plot_best_method.png', dpi=200)
    plt.close()


# ============================================================
# MAIN
# ============================================================
cfgs_he3 = {'ln':(14,14), 'raw':(16,16), 'asinh':(16,18)}
cfgs_he4 = {'ln':(16,18), 'raw':(14,14), 'asinh':(16,18)}

all_summaries = {}

for gas, path, cols, cfgs in [
    ('He-3', f'{BASE}/data/He3_ConlygasCT(1).csv', (2,3,4), cfgs_he3),
    ('He-4', f'{BASE}/data/He4_C(1).csv', (0,1,2), cfgs_he4),
]:
    print(f"\n{'='*60}")
    print(f"  {gas} C(T): WLS + Minimax on ln / raw / asinh")
    print(f"{'='*60}")

    T_ref, C_ref, uC_ref = load_csv(path, cols).T

    out_dir = f'{BASE}/results/{DATE}_{EXP_NAME}/{gas.lower().replace("-","")}'
    os.makedirs(out_dir, exist_ok=True)

    results = run_experiment(gas, T_ref, C_ref, uC_ref, cfgs)

    print(f"\n  Making plots...")
    make_plots(gas, T_ref, C_ref, uC_ref, results, out_dir)

    # ---- Write summary.json ----
    summary = {
        "experiment": f"{gas} C(T) transform WLS+MM",
        "date": DATE,
        "gas": gas,
        "property": "C (third virial coefficient)",
        "data_file": path.replace(BASE+'/', ''),
        "data_points": int(len(T_ref)),
        "T_range": [float(T_ref[0]), float(T_ref[-1])],
        "C_range": [float(C_ref[0]), float(C_ref[-1])],
        "uC_range": [float(uC_ref[0]), float(uC_ref[-1])],
        "metric": "max|(C_fit - C_ref) / u_ref|",
        "targets": {"acceptable": 1.0, "good": 0.333, "very_good": 0.167},
        "methods": [],
    }
    for rec in results:
        summary["methods"].append({
            "transform": rec["transform"],
            "wls": {
                "num_deg": rec["num_deg"], "den_deg": rec["den_deg"],
                "n_params": rec["num_deg"]+1+rec["den_deg"],
                "max_err_u": rec["wls"]["max_err_u"],
                "mean_err_u": rec["wls"]["mean_err_u"],
                "n_restarts": 8,
                "optimizer": "scipy least_squares trf (huber then linear)",
            },
            "mm": {
                "num_deg": rec["num_deg"], "den_deg": rec["den_deg"],
                "n_params": rec["num_deg"]+1+rec["den_deg"],
                "max_err_u": rec["mm"]["max_err_u"],
                "mean_err_u": rec["mm"]["mean_err_u"],
                "improvement_vs_wls_pct": rec["mm"]["improvement_vs_wls_pct"],
                "optimizer": "scipy minimize Nelder-Mead (from WLS init)",
            },
        })
    with open(f'{out_dir}/summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  -> {out_dir}/summary.json")

    # ---- Write parameters.json ----
    params = []
    for rec in results:
        params.append({
            "transform": rec["transform"],
            "function_form": "C(T) = cheby(p, u) / (1 + cheby(h, u))",
            "u_mapping": {
                "ln": "u = 2*(lnT - ln(T_min))/(ln(T_max) - ln(T_min)) - 1",
                "raw": "u = 2*(T - T_min)/(T_max - T_min) - 1",
                "asinh": "u = 2*(asinh(lnT) - asinh(lnT_min))/(asinh(lnT_max) - asinh(lnT_min)) - 1",
            }[rec["transform"]],
            "T_min": rec["T_min"], "T_max": rec["T_max"],
            "num_deg": rec["num_deg"], "den_deg": rec["den_deg"],
            "wls_coefficients": {
                "p": rec["wls"]["p"],
                "h": rec["wls"]["h"],
            },
            "mm_coefficients": {
                "p": rec["mm"]["p"],
                "h": rec["mm"]["h"],
            },
        })
    with open(f'{out_dir}/parameters.json', 'w') as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    print(f"  -> {out_dir}/parameters.json")

    # ---- Write summary.md ----
    best = min(results, key=lambda r: r['mm']['max_err_u'])
    md = f"# {gas} C(T) — WLS + Minimax Transform Comparison\n\n"
    md += f"**Date**: {DATE}  \n"
    md += f"**Data**: {len(T_ref)} points, T ∈ [{T_ref[0]:.1f}, {T_ref[-1]:.0f}] K  \n"
    md += f"**Metric**: max|(C_fit − C_ref) / u_ref|\n\n"
    md += "## Results\n\n"
    md += "| Transform | nd/dd | WLS max|err/u| | MM max|err/u| | MM improvement |\n"
    md += "|-----------|-------|--------------|--------------|----------------|\n"
    for rec in results:
        xf, nd, dd = rec['transform'], rec['num_deg'], rec['den_deg']
        w, m, imp = rec['wls']['max_err_u'], rec['mm']['max_err_u'], rec['mm']['improvement_vs_wls_pct']
        md += f"| {xf} | {nd}/{dd} | {w:.8f} | {m:.8f} | {imp:+.1f}% |\n"
    md += f"\n**Best**: {best['transform']} (MM), max|err/u| = {best['mm']['max_err_u']:.8f}\n\n"
    md += "## Best-fit Coefficients (Minimax)\n\n"
    md += f"```\np = {np.array2string(np.array(best['mm']['p']), precision=14, separator=', ')}\n"
    md += f"h = {np.array2string(np.array(best['mm']['h']), precision=14, separator=', ')}\n```\n"
    md += "\n## Files\n\n"
    md += f"- summary.json — machine-readable results\n"
    md += f"- parameters.json — all coefficients (WLS + MM for all transforms)\n"
    md += f"- plot_transform_comparison.png — all transforms comparison\n"
    md += f"- plot_best_method.png — best method diagnostic\n"

    with open(f'{out_dir}/summary.md', 'w', encoding='utf-8') as f:
        f.write(md)
    print(f"  -> {out_dir}/summary.md")

    # Print summary table
    print(f"\n  {'Transform':>8s}  {'nd/dd':>8s}  {'WLS':>12s}  {'MM':>12s}  {'improve':>8s}")
    print(f"  {'-'*55}")
    for rec in results:
        print(f"  {rec['transform']:>8s}  {rec['num_deg']}/{rec['den_deg']:<5d}  "
              f"{rec['wls']['max_err_u']:12.8f}  {rec['mm']['max_err_u']:12.8f}  "
              f"{rec['mm']['improvement_vs_wls_pct']:+7.1f}%")

print(f"\n{'='*60}")
print(f"All results saved to results/{DATE}_{EXP_NAME}/")
print(f"{'='*60}")
