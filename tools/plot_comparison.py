import argparse
from pathlib import Path
import sys
import csv
import json
import zipfile
import numpy as np
import openpyxl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter, MaxNLocator

sys.stdout.reconfigure(encoding='utf-8')
parser = argparse.ArgumentParser(description="Plot the eight comparison datasets.")
parser.add_argument("workbook", type=Path, help="Excel workbook containing the eight comparison sheets")
SOURCE = parser.parse_args().workbook
OUT = Path(__file__).resolve().parent
SINGLES = OUT / 'individual'
SINGLES.mkdir(exist_ok=True)
book = openpyxl.load_workbook(SOURCE, data_only=False)
cached = openpyxl.load_workbook(SOURCE, data_only=True)

ORDER = ['³He Bρ', '⁴He Bρ', '³He βa', '⁴He βa', '³He Cρ', '⁴He Cρ', '⁴He Dρ', 'Ne βa']
LABELS = {
    '³He Bρ': r'$^{3}$He  $B_\rho$', '⁴He Bρ': r'$^{4}$He  $B_\rho$',
    '³He βa': r'$^{3}$He  $\beta_a$', '⁴He βa': r'$^{4}$He  $\beta_a$',
    '³He Cρ': r'$^{3}$He  $C_\rho$', '⁴He Cρ': r'$^{4}$He  $C_\rho$',
    '⁴He Dρ': r'$^{4}$He  $D_\rho$', 'Ne βa': r'Ne  $\beta_a$',
}
FILES = ['3He_Brho', '4He_Brho', '3He_beta_a', '4He_beta_a', '3He_Crho', '4He_Crho', '4He_Drho', 'Ne_beta_a']
METHODS = ['This work', 'Binosi et al.', 'Zhang et al.', 'H&G']
STYLES = {
    'This work': dict(color='#087f8c', linestyle='-', marker='o'),
    'Binosi et al.': dict(color='#d68b30', linestyle='--', marker='s'),
    'Zhang et al.': dict(color='#a65778', linestyle='-.', marker='^'),
    'H&G': dict(color='#536ca6', linestyle=':', marker='D'),
}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12, 'mathtext.fontset': 'dejavusans',
    'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.unicode_minus': True,
})
datasets = {}
summary = []
residuals = []
for name in ORDER:
    sheet = book[name]
    t = np.array([sheet.cell(r, 1).value for r in range(2, sheet.max_row + 1)], dtype=float)
    y = np.array([sheet.cell(r, 2).value for r in range(2, sheet.max_row + 1)], dtype=float)
    u = np.array([sheet.cell(r, 3).value for r in range(2, sheet.max_row + 1)], dtype=float)
    assert np.all(np.isfinite(t)) and np.all(t > 0) and np.all(u > 0)
    curves = {}
    for col in range(4, sheet.max_column + 1, 2):
        header = sheet.cell(1, col).value
        assert header.endswith(' Y'), header
        method = header[:-2]
        pred = np.array([sheet.cell(r, col).value if sheet.cell(r, col).value is not None else np.nan
                         for r in range(2, sheet.max_row + 1)], dtype=float)
        mask = np.isfinite(pred)
        rvals = (pred - y) / u
        for idx in np.flatnonzero(mask):
            row = int(idx) + 2
            formula = sheet.cell(row, col + 1).value
            cached_r = cached[name].cell(row, col + 1).value
            if isinstance(cached_r, (float, int)):
                assert np.isclose(cached_r, rvals[idx], atol=1e-10, rtol=1e-8), (name, row, method)
            residuals.append([name, method, row, t[idx], y[idx], u[idx], pred[idx], rvals[idx]])
        curves[method] = (t, rvals)
        peak = int(np.nanargmax(np.abs(rvals)))
        summary.append(dict(dataset=name, method=method, N=int(mask.sum()),
                            Tmin=float(t[mask].min()), Tmax=float(t[mask].max()),
                            Emax=float(abs(rvals[peak])), peak_T=float(t[peak])))
    datasets[name] = dict(t=t, curves=curves, N=len(t))

YLIMS = [1.05, 1.05, 0.50, 0.50, 2.5, 2.5, 2.5, 0.50]

def draw(ax, name, letter, ymax):
    ds = datasets[name]
    ax.axhspan(-1/3, 1/3, color='#edf5f1', zorder=0)
    for v in [-1/3, 1/3]:
        ax.axhline(v, color='#91afa1', lw=0.85, linestyle=(0, (4, 3)), zorder=1)
    for v in [-1, 1]:
        if abs(v) <= ymax:
            ax.axhline(v, color='#aab0b6', lw=0.9, linestyle=(0, (1, 3)), zorder=1)
    ax.axhline(0, color='#a0a8ad', lw=0.65, zorder=1)
    # NaNs preserve unavailable regions; the plot does not extrapolate a comparator.
    for method in reversed(METHODS):
        if method not in ds['curves']:
            continue
        t, rvals = ds['curves'][method]
        style = STYLES[method]
        ax.plot(t, rvals, **style, lw=1.45 if method == 'This work' else 1.25,
                markersize=2.7 if method == 'This work' else 3.1,
                markerfacecolor=style['color'] if method == 'This work' else 'white',
                markeredgewidth=0.65, markevery=max(1, int(np.isfinite(rvals).sum()) // 26),
                zorder=5 if method == 'This work' else 3)
    ax.set_xscale('log')
    ax.set_xlim(ds['t'].min() / 1.08, ds['t'].max() * 1.08)
    ax.set_ylim(-ymax, ymax)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[2, 5], numticks=30))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
    ax.grid(axis='x', which='major', color='#e5e9eb', linewidth=0.6)
    ax.tick_params(direction='out', length=3.5, width=0.75, color='#7d8a91')
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['bottom', 'left']:
        ax.spines[side].set_color('#a8b2b8')
        ax.spines[side].set_linewidth(0.8)
    ax.set_title(f'({letter})  ' + LABELS[name], loc='left', fontsize=14, pad=10, color='#263941')
    ax.text(1, 1.045, f'$N={ds["N"]}$', transform=ax.transAxes, ha='right', va='bottom',
            color='#68777e', fontsize=11.5)

def handles(names, include_bound=True):
    hs = [Line2D([], [], **STYLES[m], lw=1.6, markersize=4, label=m) for m in names]
    if include_bound:
        hs.extend([Patch(facecolor='#edf5f1', edgecolor='#91afa1', linestyle='--',
                         label=r'Target: $|r|\leq1/3$'),
                   Line2D([], [], color='#aab0b6', linestyle=(0, (1, 3)), label=r'$|r|=1$')])
    return hs

fig, axes = plt.subplots(4, 2, figsize=(12.2, 12.9))
fig.subplots_adjust(left=0.085, right=0.98, bottom=0.12, top=0.965, hspace=0.55, wspace=0.21)
for i, (ax, name, ymax) in enumerate(zip(axes.flat, ORDER, YLIMS)):
    draw(ax, name, chr(97+i), ymax)
fig.supylabel(r'Normalized residual, $r=(Y_{\mathrm{method}}-Y_{\mathrm{ref}})/u$',
              x=0.018, y=0.55, fontsize=14, color='#263941')
fig.supxlabel(r'Temperature, $T$ (K)', y=0.074, fontsize=14, color='#263941')
fig.legend(handles=handles(METHODS), loc='lower center', bbox_to_anchor=(0.53, 0.008),
           ncol=3, frameon=False, fontsize=11.5, handlelength=2.5, columnspacing=2.3, labelspacing=0.9)
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(OUT / f'fig-eight-method-comparison.{ext}', dpi=450, facecolor='white')
plt.close(fig)

for i, (name, stem, ymax) in enumerate(zip(ORDER, FILES, YLIMS)):
    fig, ax = plt.subplots(figsize=(7.4, 4.7))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.87, bottom=0.31)
    draw(ax, name, chr(97+i), ymax)
    ax.set_xlabel(r'Temperature, $T$ (K)', fontsize=13)
    ax.set_ylabel(r'Normalized residual, $r$', fontsize=13)
    hs = handles([m for m in METHODS if m in datasets[name]['curves']], include_bound=True)
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.54, 0.025), ncol=3,
               frameon=False, fontsize=10.5, handlelength=2.3, columnspacing=1.4)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(SINGLES / f'{stem}.{ext}', dpi=400, facecolor='white')
    plt.close(fig)

with (OUT / 'residuals_recomputed.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['Dataset','Method','Excel row','T (K)','Reference Y','u','Method Y','Normalized residual'])
    writer.writerows(residuals)
with (OUT / 'comparison_summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader(); writer.writerows(summary)
(OUT / 'comparison_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
with zipfile.ZipFile(OUT / 'eight-individual-figures.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(SINGLES.iterdir()):
        z.write(p, p.name)
print(f'Created 8 individual figures and combined 4x2 figure; {len(summary)} method/dataset curves, {len(residuals)} residuals checked.')
for item in summary:
    print(item['dataset'], item['method'], item['N'], f"Emax={item['Emax']:.8g}")
