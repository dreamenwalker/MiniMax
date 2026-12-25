"""
Compare this work (minimax Chebyshev rational) against the rational-function
reconstruction of Su et al. 2026 (Cryogenics manuscript, compare/
Virial_RF_Final_Functions.m), evaluated on OUR paper's reference data.

The Su et al. fitted parameters (23 coefficient models) are transcribed at
full precision from Virial_RF_Final_Functions.m; the evaluation (temperature
mapping g1-g23, power/Chebyshev series, rational P/Q) is a line-by-line port
of the MATLAB code. Emax = max|(Yhat - Y)/u| is computed at our reference
nodes with our k=1 reference uncertainties, restricted to each model's valid
temperature range (same convention as Table 4 for Binosi/Zhang/H&G).

Outputs:
  PAPER/latex_template/figures/fig_su_comparison.png  (fig2_barchart style)
  results/2026-10-10_su_rf_comparison/summary.json
"""
import numpy as np
import json, os, sys, io

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from seed_refit_all import load_csv_generic, resolve_csv, LIT_DIR, DATA_ROOT, BASE

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 10.5,
    'axes.labelsize': 11.5, 'axes.titlesize': 12.5,
    'figure.dpi': 200, 'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
})
FIG_DIR = os.path.join(BASE, 'PAPER', 'latex_template', 'figures')
OUT_DIR = os.path.join(BASE, 'results', '2026-10-10_su_rf_comparison')
os.makedirs(OUT_DIR, exist_ok=True)

# The 4 mojibake datasets: summary.json 'file' field is GBK-mojibake, so
# resolve_csv cannot match; use the explicit on-disk relative paths
# (same overrides as seed_refit_patch4.py).
CSV_OVERRIDE = {
    'He3_He3_beta_a': os.path.join('He3', 'acoustic', 'second_acoustic', 'He3_beta_a.csv'),
    'He4_He4_beta_a': os.path.join('He4', 'acoustic', 'second_acoustic', 'He4_beta_a.csv'),
    'Ne_natural': os.path.join('Ne', 'density', 'second_density', 'natural.csv'),
    'Ne_natural_beta_a': os.path.join('Ne', 'acoustic', 'natural_beta_a.csv'),
}

# ---------------------------------------------------------------------------
# Su et al. 2026 coefficient models (transcribed from Virial_RF_Final_Functions.m)
# fields: mapping id, mapping parameters, basis, p, q, valid T range, their
# achieved_metric (max |uncertainty-normalized residual| at their nodes).
# ---------------------------------------------------------------------------
RF = {
    'he3_b_rho': dict(m='g20', mp=[1.0234566646013212, 1.7074718527115793], basis='chebyshev',
        p=[-62.521043425528582, 110.7069285623768, -34.401425257649109, -0.24979093297232258,
           0.41479898798324599, -0.83863670654093547, 0.7129356885571182, -0.13285627914219245,
           0.0015124190190296642],
        q=[0.43081090709567854], Tr=(0.5, 1000), ach=0.13913455403358199),
    'he3_c_rho': dict(m='g11', mp=[0.69848261596588379, 2.7510281142570432], basis='power',
        p=[1302.6568112300524, 61420.495762926934, 998344.18515758286, 4015711.5772186518,
           -14928737.952015506, 18626312.693489175, -9573405.4201052357, 1714691.5927870241],
        q=[40.196913547842833, 545.60190972073201, 1513.0872060489003, 1966.3654483981729,
           176.76506271769873, -2188.448247214068, 1335.8905607355105, 2773.2591681367353,
           -2786.2839520625048, 843.57347357296987], Tr=(0.5, 3000), ach=0.95719451124883415),
    'he3_d_rho': dict(m='g9', mp=[0.43802060419465094], basis='chebyshev',
        p=[25648.236449263648, -46687.49892384679, 36942.762519749143, -24519.718529311587,
           13099.435141403052, -5715.7356964832434, 1774.9603227907671, -265.11515014306241],
        q=[0.43669599377646123, 1.2707676598094624, 0.12964801504892387, 0.27686268442276951],
        Tr=(2.6, 2000), ach=0.27292375369989502),
    'he3_beta_a': dict(m='g20', mp=[0.46486439776491134, 1.8814728086624941], basis='power',
        p=[-28.433249107390431, 149.83671678940007, -108.99527712864567, 539.88312610267326,
           -465.19510961902296, 40.998040563379263, -143.92812970043747, 135.64689256881908,
           48.770230622377149, -70.17391243255183, 18.577759028960248],
        q=[0.99786415437390807, 3.9249131291358452, 1.1054004294748057], Tr=(0.5, 1000),
        ach=0.25839355217917931),
    'he3_b_epsilon': dict(m='g9', mp=[3.5947917090208752], basis='power',
        p=[0.58910272413592224, -532.75929942480263, -120689.38110623653, -119831.70299298178],
        q=[1062.4154774574954, 413.6326599735271, 79.494919077433423, 12.385813105307196],
        Tr=(0.5, 2000), ach=0.17198055020214029),
    'he3_c_epsilon': dict(m='g11', mp=[3.7043895295082114, 0.40031837838251233], basis='chebyshev',
        p=[-0.3462944454521879, -0.069179462741666337, 0.29925000352538994, 0.00078690818789577816,
           -0.28048083853923378, -0.045684933581482422, -0.032562678819346387, 0.0027903696505394426,
           -0.01183625409956077, 0.01034929358971598, -0.00024357408951325305, 0.0056929864255727469,
           -0.0005855041344316939, 0.0016342243403328718],
        q=[0.026895362244806112, -1.1631229515910182, 0.098943351495438259, 0.7735626636858931],
        Tr=(1.0, 3000), ach=0.33150860918677183),
    'he4_b_rho': dict(m='g11', mp=[1.1470160955421818, 1.6873555702251557], basis='power',
        p=[-113.48282020599036, 132.30754076869718, -39.061893412398099, 60.82350701427292,
           -74.075229623699883, 58.517199972092257, -38.26948838337006, 15.931170903415586,
           -3.4636658335795691, 0.30593440131185473],
        q=[0.84055718311192928, 0.15179622493041017], Tr=(0.5, 1000), ach=0.26910854242829768),
    'he4_c_rho': dict(m='g11', mp=[1.1162194252002797, 0.78332089375998293], basis='power',
        p=[861.02570437624354, 2241.2085915648277, -3285.8765784441421, 2335.5805242642409,
           -2031.6710429720613, 1821.6276143281666, -1534.4020085523896, 1164.7624142439993,
           -599.87172558408383, 172.92877545913348, -22.493462079279876, 0.14660550697574518,
           0.1625106179995319],
        q=[0.64161116629279646], Tr=(1.0, 3000), ach=1.8171544029893194),
    'he4_d_rho': dict(m='g11', mp=[2.4256932604311103, 0.63648938844343594], basis='power',
        p=[3617.5747953897853, -2551.1908185223706, 1922.2936095430975, 1127.3744302509115,
           -2068.6523162920971, 790.54772191895222, -93.616276421754705],
        q=[], Tr=(10.0, 2000), ach=0.2559073200873172),
    'he4_beta_a': dict(m='g20', mp=[1.2978810543364092, 1.4944902112632239], basis='power',
        p=[-29.392302689542198, 152.62971180175154, -72.427291055041238, 15.177912237601157,
           -96.189417452487405, 81.11908219321333, -49.730970430357594, 9.0516085325104658,
           47.375767272810165, -18.757011625190497, -53.765692366251571, 65.953875308654645,
           -29.964171805461771, 5.0763399695308893],
        q=[0.57339779085277298], Tr=(0.5, 1000), ach=0.077480567642593007),
    'he4_b_epsilon': dict(m='g12', mp=[], basis='chebyshev',
        p=[-12.88051614497242, -12.769166676079209, -9.9741543593316013, -6.1557480303755723,
           -0.43003447714178122, -1.030373818471664],
        q=[-0.25826075420678507, -0.71481781965298685, 0.25436284489609201],
        Tr=(0.5, 2000), ach=0.17055077168934896),
    'he4_c_epsilon': dict(m='g14', mp=[4.5914519967720953, 0.5], basis='chebyshev',
        p=[-0.41079514594447525, -0.33646344367914666, 0.24157920398834967, 0.21972590974759831,
           0.062366223085965809, 0.027082273484759979, 0.016870705232130016, 0.0057933395122235143,
           0.0019526775697609907, 0.001640638599065042, 0.00080917008186911945,
           -0.0014017301367913245, -0.0010518399977415978],
        q=[0.57555245587326098, -0.86068852667138196, -0.43743291726685313],
        Tr=(1.0, 3000), ach=0.29529640822535952),
    'ne_b_rho': dict(m='g5', mp=[], basis='power',
        p=[3.4300063272302257, 74.369717390660654, 81.758636204347226, -7.5894489527180031,
           -31.007437381754546, 8.1181531958985982],
        q=[3.4420595129745397, 4.4271704316990599, 2.5173550029196843, 0.53267770977737228],
        Tr=(4.0, 5000), ach=0.12440926858925394),
    'ne_beta_a': dict(m='g6', mp=[], basis='power',
        p=[-378470.270647022, 3510217.6182316551, -18740353.952068586, 36430621.92812743,
           -14804481.669576906],
        q=[42.20941199510478, 1803.0657864104378, 448.61572570816509, 264654.87404848367,
           -83681.584807295047, 134458.15405831608], Tr=(4.0, 5000), ach=0.12202631171125411),
    'ne_c_epsilon': dict(m='g9', mp=[0.34986616808072213], basis='chebyshev',
        p=[-22.37063228635899, 39.55476364044182, -27.218990628127639, 12.709298439906249,
           -1.8830939404065936, -3.5368056332819462, 4.2592495997273918, -2.9248068012475175,
           1.3835530233840676, -0.4585943872678987, 0.097805920892873072, -0.0096413694941594325],
        q=[-1.6797645615573933, 1.1729798084876442, -0.52270039683732228, 0.17855537934027785],
        Tr=(20.0, 2000), ach=1.21689326636835),
    'ar_b_rho': dict(m='g2', mp=[], basis='chebyshev',
        p=[-9.2519991665715651, 67.181580889318624],
        q=[1.1061753135294972, 0.23393417544740353, 0.031232113372007722, 0.0048536556003536428],
        Tr=(50.0, 2000), ach=0.29165149181636707),
    'ar_beta_a': dict(m='g18', mp=[1.100983389543521], basis='power',
        p=[22.009667452716187, 109.03575594568771, -41.53114904350349, -0.56467653078897151,
           2.6579644634350363],
        q=[0.88575692704722619], Tr=(50.0, 2000), ach=0.2074375863072504),
    'ar_b_epsilon': dict(m='g7', mp=[], basis='power',
        p=[2.804479862772979, 2.6876489537060704],
        q=[0.26060650280737063, -0.49085619897166582, 0.11819566003914865],
        Tr=(50.0, 2000), ach=0.11203501320077842),
    'ar_c_epsilon': dict(m='g13', mp=[2.0355966139559585], basis='chebyshev',
        p=[-68.413950754392246, -95.523651338437958],
        q=[1.1943373150265428, 0.11713603691725358, -0.080907741781670248],
        Tr=(50.0, 2000), ach=0.21980132565370653),
    'kr_b_rho': dict(m='g13', mp=[0.63583663665834245], basis='chebyshev',
        p=[8.101111595147044, 59.880117646930778, 7.0708259519039123, -4.3279109444866037],
        q=[1.1887723018867042, 0.2316788352232062], Tr=(70.0, 5000), ach=0.022839613982395826),
    'kr_c_rho': dict(m='g21', mp=[], basis='power',
        p=[688.10794042193538, 2052.2327709826645, -13022.534432164553, 26406.408803703001,
           -17057.121528458149],
        q=[-1.5840135208074186, 0.65713824138862831], Tr=(120.0, 5000), ach=0.052455281577286107),
    'kr_beta_a': dict(m='g13', mp=[0.61325356087829574], basis='chebyshev',
        p=[24.597348883215325, 91.220988668709168, -20.350180102252569],
        q=[0.74983529599318344], Tr=(115.78, 5000), ach=0.040041722331589605),
    'kr_b_epsilon': dict(m='g2', mp=[], basis='chebyshev',
        p=[5.0852100777237874],
        q=[0.46063226785964534, -0.036875054700172119, 0.037320749737698632],
        Tr=(115.78, 5000), ach=0.07792207709287538),
}

# Our paper datasets (results/2026-08-20_bestofk_paper.json dname) -> Su et al. id.
# He3/He4 C_beta (gamma_a) excluded: Su et al. model R*T*gamma_a, a different
# quantity, so no like-for-like comparison is possible.
MAP_TO_RF = {
    'Ar_Ar40_C': 'ar_c_epsilon',
    'Ar_Beps_Ar40': 'ar_b_epsilon',
    'Ar_argon_B_with_uncertainty': 'ar_b_rho',
    'Ar_argon_beta_a_with_uncertainty': 'ar_beta_a',
    'He3_Beps_He3_k1': 'he3_b_epsilon',
    'He3_He3_B': 'he3_b_rho',
    'He3_He3_C': 'he3_c_rho',
    'He3_He3_C_jiedian_k=1': 'he3_c_epsilon',
    'He3_He3_D': 'he3_d_rho',
    'He3_He3_beta_a': 'he3_beta_a',
    'He4_Beps_He4_k1': 'he4_b_epsilon',
    'He4_He4_B': 'he4_b_rho',
    'He4_He4_C': 'he4_c_rho',
    'He4_He4_C_jiedian_k=1': 'he4_c_epsilon',
    'He4_He4_D': 'he4_d_rho',
    'He4_He4_beta_a': 'he4_beta_a',
    'Kr_Kr': 'kr_b_epsilon',
    'Kr_Kr_B2__J_ger_et_al___JCP_2016_': 'kr_b_rho',
    'Kr_Kr_B3__J_ger_et_al___JCP_2016_': 'kr_c_rho',
    'Kr_Kr_beita': 'kr_beta_a',
    'Ne_NE20_C': 'ne_c_epsilon',
    'Ne_natural': 'ne_b_rho',
    'Ne_natural_beta_a': 'ne_beta_a',
}


def _norm_sym(x, x_min, x_max):
    return 2.0 * (x - x_min) / (x_max - x_min) - 1.0


def _norm_unit(x, x_min, x_max):
    return (x - x_min) / (x_max - x_min)


def mapping_value(mid, T, t_min, t_max, par):
    """Line-by-line port of mapping_value() in Virial_RF_Final_Functions.m."""
    log_T = np.log(T)
    log_min, log_max = np.log(t_min), np.log(t_max)
    h = _norm_sym(log_T, log_min, log_max)
    u_log = _norm_unit(log_T, log_min, log_max)
    inverse_T = 1.0 / T
    v = _norm_sym(inverse_T, 1.0 / t_max, 1.0 / t_min)
    if mid == 'g1':
        return T
    if mid in ('g5', 'g22'):
        return h
    if mid == 'g2':
        return log_T
    if mid == 'g3':
        return inverse_T
    if mid == 'g4':
        return _norm_sym(T, t_min, t_max)
    if mid == 'g6':
        return u_log
    if mid == 'g7':
        return v
    if mid == 'g21':
        z = T ** (-0.5)
        return _norm_unit(z, t_max ** (-0.5), t_min ** (-0.5))
    if mid == 'g23':
        z = T ** (-1.5)
        return _norm_sym(z, t_max ** (-1.5), t_min ** (-1.5))
    if mid == 'g12':
        return np.arcsinh(log_T)
    if mid == 'g19':
        return _norm_sym(np.arcsinh(log_T), np.arcsinh(log_min), np.arcsinh(log_max))
    if mid == 'g9':
        return u_log ** par[0]
    if mid == 'g13':
        return np.arcsinh(par[0] * h)
    if mid == 'g16':
        return np.sign(v) * np.abs(v) ** par[0]
    if mid == 'g18':
        return 2.0 * u_log ** par[0] - 1.0
    if mid in ('g11', 'g20'):
        c, width = par[0], par[1]
        z = np.arcsinh((log_T - c) / width)
        if mid == 'g11':
            return z
        z_min = np.arcsinh((log_min - c) / width)
        z_max = np.arcsinh((log_max - c) / width)
        return _norm_sym(z, min(z_min, z_max), max(z_min, z_max))
    if mid == 'g14':
        beta, k = par[0], par[1]
        return np.tanh(k * np.arcsinh(beta * h)) / np.tanh(k)
    raise ValueError(f'unhandled mapping {mid}')


def series_value(coefficients, basis, x):
    """Port of series_value() (ascending power / Chebyshev T_n recurrence)."""
    c = np.asarray(coefficients, dtype=float)
    if c.size == 0:
        return np.zeros_like(x)
    if basis == 'power':
        y = np.zeros_like(x)
        for ci in c[::-1]:
            y = y * x + ci
        return y
    t0 = np.ones_like(x)
    y = c[0] * t0
    if c.size >= 2:
        t1 = x.copy()
        y = y + c[1] * t1
        for i in range(2, c.size):
            t2 = 2.0 * x * t1 - t0
            y = y + c[i] * t2
            t0, t1 = t1, t2
    return y


def rf_eval(rf_id, T):
    """Su et al. coefficient evaluation; returns Yhat at T (unit_scale = 1)."""
    m = RF[rf_id]
    t_min, t_max = m['Tr']
    u = mapping_value(m['m'], np.asarray(T, float), t_min, t_max, m['mp'])
    if m['basis'] == 'chebyshev':
        endpoints = mapping_value(m['m'], np.array([t_min, t_max]), t_min, t_max, m['mp'])
        x = _norm_sym(u, min(endpoints), max(endpoints))
    else:
        x = u
    P = series_value(m['p'], m['basis'], x)
    Q = series_value(np.concatenate([[1.0], np.asarray(m['q'], float)]), m['basis'], x)
    return P / Q


def load_ours(dname):
    sf = os.path.join(LIT_DIR, dname, 'summary.json')
    with open(sf, 'r', encoding='utf-8', errors='replace') as f:
        s = json.load(f)
    if dname in CSV_OVERRIDE:
        fpath = os.path.join(DATA_ROOT, CSV_OVERRIDE[dname])
    else:
        fpath = resolve_csv(s['file'], s['data_points'])
    return load_csv_generic(fpath)


def main():
    paper = json.load(open(os.path.join(BASE, 'results', '2026-08-20_bestofk_paper.json'),
                           encoding='utf-8'))
    paper_by_dname = {r['dname']: r for r in paper}

    rows, excluded = [], []
    for r in paper:
        dname = r['dname']
        rf_id = MAP_TO_RF.get(dname)
        if rf_id is None:
            excluded.append(dname)
            continue
        T, Y, u = load_ours(dname)
        t_min, t_max = RF[rf_id]['Tr']
        in_range = (T >= t_min) & (T <= t_max)
        n_out = int((~in_range).sum())
        if n_out:
            print(f'WARNING {dname}: {n_out}/{len(T)} points outside Su et al. valid range '
                  f'[{t_min}, {t_max}] K — excluded from BOTH bars')
        Tm, Ym, um = T[in_range], Y[in_range], u[in_range]
        with np.errstate(all='ignore'):
            yhat = rf_eval(rf_id, Tm)
        if not np.all(np.isfinite(yhat)):
            print(f'WARNING {dname}: non-finite Su et al. evaluation')
        r_abs = np.abs((yhat - Ym) / um)
        su_emax = float(r_abs.max())
        i_worst = int(r_abs.argmax())
        mm_emax = r['mm']  # paper Table 2 value (full in-sample range)
        rows.append({
            'dname': dname, 'rf_id': rf_id, 'gas': r['gas'], 'coef': r['coef'], 'N': int(len(Tm)),
            'n_out_of_range': n_out, 'mm': mm_emax, 'su': su_emax,
            'su_worst_T': float(Tm[i_worst]),
            'su_achieved_their_nodes': RF[rf_id]['ach'],
            'improvement_pct': (su_emax - mm_emax) / su_emax * 100 if su_emax > 0 else 0.0,
        })

    rows.sort(key=lambda d: d['dname'])
    gas_short = {'He3': 'He-3', 'He4': 'He-4', 'Ne': 'Ne', 'Ar': 'Ar', 'Kr': 'Kr'}

    print(f"\n{'dname':<34s} {'Su':>9s} {'ours':>9s} {'their ach.':>10s} {'imp%':>7s}")
    for d in rows:
        print(f"{d['dname']:<34s} {d['su']:>9.4f} {d['mm']:>9.4f} "
              f"{d['su_achieved_their_nodes']:>10.4f} {d['improvement_pct']:>7.1f}")
    wins = sum(1 for d in rows if d['mm'] < d['su'])
    print(f"\nThis work lower Emax on {wins}/{len(rows)} comparable datasets")
    print('excluded (no like-for-like Su model):', excluded)
    print('\nComputed-vs-their-achieved cross-check (rel gap > 2% => their fit nodes '
          'differ from our reference data):')
    for d in rows:
        ach = d['su_achieved_their_nodes']
        if abs(d['su'] - ach) / ach > 0.02:
            print(f"  {d['dname']:<34s} computed {d['su']:.4f} vs achieved {ach:.4f} "
                  f"(worst at T = {d['su_worst_T']:.3g} K)")

    # fig2_barchart style: paired bars, log y, sorted by relative improvement
    rows_sorted = sorted(rows, key=lambda d: d['improvement_pct'], reverse=True)
    labels = [f"{gas_short.get(d['gas'], d['gas'])}-{d['coef']}" for d in rows_sorted]
    mm_vals = [d['mm'] for d in rows_sorted]
    su_vals = [d['su'] for d in rows_sorted]
    xpos = np.arange(len(rows_sorted))

    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(xpos - 0.2, su_vals, width=0.4, color='#bdbdbd', edgecolor='white', lw=0.3,
           label='Su et al. 2026 (rational functions)')
    ax.bar(xpos + 0.2, mm_vals, width=0.4, color='#4daf4a', edgecolor='white', lw=0.3,
           label='Minimax (this work)')
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=70, ha='right', fontsize=9)
    ax.set_ylabel('$E_{\\max}$')
    ax.set_yscale('log')
    ax.legend(fontsize=8.5, loc='upper left')
    ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    out = os.path.join(FIG_DIR, 'fig_su_comparison.png')
    plt.savefig(out, dpi=200)
    plt.close()
    print(f'\nsaved {out}')

    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump({'rows': rows, 'excluded': excluded, 'wins': wins}, f, indent=2,
                  ensure_ascii=False)
    print(f'wrote {os.path.join(OUT_DIR, "summary.json")}')


if __name__ == '__main__':
    main()
