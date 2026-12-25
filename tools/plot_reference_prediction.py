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
SINGLES = OUT / 'individual_reference_prediction'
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
    datasets[name] = dict(t=t, y=y, u=u, curves=curves, N=len(t))

PROPERTIES = [r'$B_\rho$', r'$B_\rho$', r'$\beta_a$', r'$\beta_a$',
              r'$C_\rho$', r'$C_\rho$', r'$D_\rho$', r'$\beta_a$']
UNITS = [3, 3, 3, 3, 6, 6, 9, 3]
LIMITS = [(-2000, 25), (-2000, 25), (-2000, 50), (-2000, 50),
          (-4e6, 3000), (-4e6, 3000), (0, 4500), (-7e5, 50)]
LINEAR_WIDTHS = [10, 10, 10, 10, 100, 100, None, 10]

def draw(ax, name, i):
    ds = datasets[name]
    sheet = book[name]
    t, y, u = ds['t'], ds['y'], ds['u']
    ax.axhline(0, color='#c0c9cd', lw=0.7, zorder=0)
    for method in reversed(METHODS):
        for col in range(4, sheet.max_column + 1, 2):
            if sheet.cell(1, col).value != method + ' Y':
                continue
            pred = np.array([sheet.cell(r, col).value if sheet.cell(r, col).value is not None else np.nan
                             for r in range(2, sheet.max_row + 1)], dtype=float)
            # Lines connect supplied predictions only, without interpolation or extrapolation.
            style = STYLES[method]
            ax.plot(t, pred, color=style['color'], linestyle=style['linestyle'],
                    lw=1.75 if method == 'This work' else 1.45,
                    zorder=4 if method == 'This work' else 3)
    ax.plot(t, y, linestyle='none', marker='o', ms=3.2, markerfacecolor='white',
            markeredgecolor='#54636a', markeredgewidth=0.65, alpha=0.9,
            zorder=5, label='Reference data')
    ax.set_xscale('log')
    if LINEAR_WIDTHS[i] is not None:
        ax.set_yscale('symlog', linthresh=LINEAR_WIDTHS[i], linscale=0.8)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_ylim(*LIMITS[i])
    ax.set_xlim(t.min()/1.08, t.max()*1.08)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[2, 5], numticks=30))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(which='major', color='#e3e8ea', linewidth=0.6, zorder=0)
    ax.tick_params(direction='out', length=3.5, width=0.75, color='#7d8a91')
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['bottom', 'left']:
        ax.spines[side].set_color('#a8b2b8')
        ax.spines[side].set_linewidth(0.8)
    ax.set_title(f'({chr(97+i)})  '+LABELS[name], loc='left', fontsize=14, pad=11, color='#263941')
    ax.text(1, 1.045, f'$N={ds["N"]}$', transform=ax.transAxes, ha='right', va='bottom',
            color='#68777e', fontsize=11.5)
    exponent = UNITS[i]
    unit = rf'$\mathrm{{cm^{{{exponent}}}\,mol^{{-{exponent//3}}}}}$'
    ax.set_ylabel(PROPERTIES[i] + ' (' + unit + ')', fontsize=12.5)

def handles(names):
    hs = [Line2D([], [], color='#54636a', linestyle='none', marker='o', ms=4.3,
                 markerfacecolor='white', markeredgewidth=0.8, label='Reference data')]
    hs.extend(Line2D([], [], color=STYLES[m]['color'], linestyle=STYLES[m]['linestyle'],
                     lw=1.8, label=m) for m in names)
    return hs

fig, axes = plt.subplots(4, 2, figsize=(12.8, 13.3))
fig.subplots_adjust(left=0.10, right=0.975, bottom=0.12, top=0.965, hspace=0.53, wspace=0.32)
for i, (ax, name) in enumerate(zip(axes.flat, ORDER)):
    draw(ax, name, i)
fig.supxlabel(r'Temperature, $T$ (K)', y=0.076, fontsize=14, color='#263941')
fig.legend(handles=handles(METHODS), loc='lower center', bbox_to_anchor=(0.54, 0.033),
           ncol=5, frameon=False, fontsize=11.5, handlelength=2.6, columnspacing=1.8)
fig.text(0.54, 0.014, 'Symmetric-log y-axis in (a–f, h); linear y-axis in (g). Lines connect tabulated predictions.',
         ha='center', fontsize=10, color='#697a82')
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(OUT / f'fig-eight-reference-prediction.{ext}', dpi=450, facecolor='white')
plt.close(fig)

for i, (name, stem) in enumerate(zip(ORDER, FILES)):
    fig, ax = plt.subplots(figsize=(7.7, 5.0))
    fig.subplots_adjust(left=0.16, right=0.975, top=0.87, bottom=0.29)
    draw(ax, name, i)
    ax.set_xlabel(r'Temperature, $T$ (K)', fontsize=13)
    available = [m for m in METHODS if m in datasets[name]['curves']]
    fig.legend(handles=handles(available), loc='lower center', bbox_to_anchor=(0.55, 0.05),
               ncol=3, frameon=False, fontsize=10.5, handlelength=2.5, columnspacing=1.6)
    note = 'Linear y-axis.' if LINEAR_WIDTHS[i] is None else 'Symmetric-log y-axis.'
    fig.text(0.55, 0.018, note + ' Lines connect tabulated predictions.',
             ha='center', fontsize=9, color='#697a82')
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(SINGLES / f'{stem}.{ext}', dpi=400, facecolor='white')
    plt.close(fig)

with zipfile.ZipFile(OUT / 'eight-reference-prediction-individual.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in sorted(SINGLES.iterdir()):
        if p.suffix in ['.png', '.pdf', '.svg']:
            z.write(p, p.name)
print('Created new reference/prediction combined figure and 8 individual figures; original residual figures retained.')
