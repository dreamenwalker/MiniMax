"""Seed sensitivity check: re-fit MM for 4 representative datasets with fixed seeds,
compare to saved results from 2026-07-15_all_gases_literature."""
import numpy as np
from scipy.optimize import least_squares, minimize
import json, os, sys, io

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

BASE = os.path.dirname(os.path.abspath(__file__)) + '/..'
DATA_ROOT = os.path.join(BASE, 'dataset')
LIT_DIR = os.path.join(BASE, 'results', '2026-07-15_all_gases_literature')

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

def fit_wls(u, y, uy, nd, dd, n_restarts=3):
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
    xr=np.log(Tv); xmin=np.log(Tmin); xmax=np.log(Tmax)
    return 2*(xr-xmin)/(xmax-xmin) - 1, xmin, xmax

def load_csv_generic(path):
    for enc in ['utf-8-sig', 'utf-8', 'gbk', 'latin-1']:
        try:
            data = np.genfromtxt(path, delimiter=',', skip_header=1, encoding=enc, usecols=(0,1,2))
            if len(data) > 0 and not np.all(np.isnan(data[:,0])):
                break
        except: continue
    data = data[~np.isnan(data[:,0])]
    return data[:,0], data[:,1], data[:,2]

def get_degrees(N):
    if N < 20:   return [(6,4),(8,6)]
    if N < 40:   return [(8,6),(10,8),(12,10)]
    if N < 60:   return [(10,8),(12,10),(14,12)]
    return [(12,10),(14,12),(14,14),(16,16)]

TARGETS = ['He3_He3_C', 'Ne_NE20_C', 'He3_He3_C_beita', 'Ar_argon_B_with_uncertainty']
SEEDS = [42, 43, 44]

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

for dname in TARGETS:
    sf = os.path.join(LIT_DIR, dname, 'summary.json')
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    fpath = resolve_csv(s['file'], s['data_points'])
    if fpath is None:
        print(f"SKIP {dname}: CSV not found")
        continue
    T, Y, u = load_csv_generic(fpath)
    N = len(T); Tmin, Tmax = T[0], T[-1]
    saved_mm = s['best']['mm_max_err_u']
    saved_deg = (s['best']['num_deg'], s['best']['den_deg'])
    print(f"\n=== {dname}: N={N}, saved MM={saved_mm:.4f} @ deg{saved_deg} ===")
    for seed in SEEDS:
        np.random.seed(seed)
        u_map, _, _ = make_u('ln', T, Tmin, Tmax)
        best_mm, best_deg, mm_at_saved = np.inf, None, None
        for nd, dd in get_degrees(N):
            Nn = nd + 1
            try:
                tw, _ = fit_wls(u_map, Y, u, nd, dd, n_restarts=3)
                tm, em = do_mm(tw, u_map, Y, u, Nn)
            except Exception:
                continue
            if em < best_mm:
                best_mm, best_deg = em, (nd, dd)
            if (nd, dd) == saved_deg:
                mm_at_saved = em
        same = "SAME" if best_deg == saved_deg else "DIFF"
        print(f"  seed={seed}: best MM={best_mm:.4f} @ deg{best_deg} [{same}], "
              f"MM@saved_deg={mm_at_saved:.4f}")
