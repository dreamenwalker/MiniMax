from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.path import Path as MarkerPath

CHECK = MarkerPath([(-0.5, 0), (-0.15, -0.35), (0.55, 0.5)],
                   [MarkerPath.MOVETO, MarkerPath.LINETO, MarkerPath.LINETO])
CHECK_COLOR = '#d9c18d'
THRESHOLD = 1 / 3

OUT = Path(__file__).resolve().parent
# Preserve the reported precision of the minimax values.
data = [
    ['0.03823', '0.03708', '0.07349', '0.2233', '0.009401'],
    ['0.7739', '0.8641', '0.07233', None, '0.007023'],
    ['0.239561', '0.2348', '0.06236', None, None],
    ['0.03687', '0.03295', '0.06872', '0.1104', '0.0005079'],
    ['0.296810', '0.299728', '0.2068', None, None],
    ['0.005537', '0.005551', '0.003094', '0.0009915', '0.0001101'],
    ['0.269624', '0.294000', '0.289007', '0.1285', None],
]
row_keys = ['B_rho', 'C_rho', 'D_rho', 'beta_a', 'RT_gamma_a', 'B_epsilon', 'C_epsilon']
gases = ['3He', '4He', 'Ne', 'Ar', 'Kr']
values = np.array([[float(x) if x is not None else np.nan for x in row] for row in data])
assert np.isfinite(values).sum() == 29
assert (values < THRESHOLD).sum() == 27
assert np.nanmax(values) < 1
with (OUT / 'fig-hotmap-v1-data.csv').open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['Coefficient'] + gases)
    writer.writerows([[key] + row for key, row in zip(row_keys, data)])

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11,
    'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42,
    'svg.fonttype': 'none', 'axes.unicode_minus': False,
})
norm = LogNorm(1e-4, 1)
anchors = [(1e-4, '#427e89'), (1e-3, '#93bfc4'), (1e-2, '#c5dedd'),
           (1e-1, '#e5eeeb'), (THRESHOLD, '#f5f3ec'), (1, '#d69b81')]
cmap = LinearSegmentedColormap.from_list('teal_sand', [(float(norm(v)), c) for v, c in anchors])
cmap.set_bad('#f4f5f6')
fig = plt.figure(figsize=(11.8, 5.5), facecolor='white')
ax = fig.add_axes([0.19, 0.05, 0.64, 0.85])
im = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect='auto')
ax.set_xticks(range(5), [r'$^{3}$He', r'$^{4}$He', 'Ne', 'Ar', 'Kr'])
ax.xaxis.tick_top()
ax.tick_params(axis='x', length=0, pad=13, labelsize=13)
ax.set_yticks(range(7), [r'$B_\rho$', r'$C_\rho$', r'$D_\rho$', r'$\beta_a$',
                       r'$RT\gamma_a$', r'$B_\varepsilon$', r'$C_\varepsilon$'])
ax.tick_params(axis='y', length=0, pad=12, labelsize=13)
for s in ax.spines.values():
    s.set_visible(False)
for y in np.arange(-0.5, 7, 1):
    ax.axhline(y, color='white', lw=1.6)
for x in np.arange(-0.5, 5, 1):
    ax.axvline(x, color='white', lw=1.6)
for y in [2.5, 4.5]:
    ax.axhline(y, color='white', lw=4)

for i, row in enumerate(data):
    for j, label in enumerate(row):
        if label is None:
            ax.text(j, i, '\u2014', ha='center', va='center', color='#a4adb3', fontsize=12)
        else:
            value = float(label)
            color = '#ffffff' if value < 0.0003 else '#24363d'
            ax.text(j, i, f'{value:.4f}', ha='center', va='center', fontsize=13, fontweight='semibold', color=color)
            if value < THRESHOLD:
                ax.plot(j + 0.385, i - 0.29, marker=CHECK, ms=6.4, linestyle='none',
                        markerfacecolor='none', markeredgecolor=CHECK_COLOR,
                        markeredgewidth=1.1, clip_on=True)

for start, end, label in [(0, 2, 'Density'), (3, 4, 'Acoustic'), (5, 6, 'Dielectric')]:
    ax.text(-1.06, (start + end)/2, label, rotation=90, ha='center', va='center',
            color='#5d6c73', fontsize=13, clip_on=False)
    ax.plot([-0.94, -0.94], [start - 0.36, end + 0.36], color='#d8dfe1', lw=1.2, clip_on=False)
ax.set_xlim(-0.5, 4.5)
ax.set_ylim(6.5, -0.5)

cax = fig.add_axes([0.864, 0.40, 0.018, 0.44])
cb = fig.colorbar(im, cax=cax)
cb.set_ticks([1e-4, 1e-3, 1e-2, 1e-1, THRESHOLD, 1])
cb.set_ticklabels([r'$10^{-4}$', r'$10^{-3}$', r'$10^{-2}$', '0.1', r'$1/3$', '1'])
cb.ax.tick_params(labelsize=11.5, length=2.5, width=0.6, color='#a8b2b6')
cb.outline.set_edgecolor('#b4bfc2')
cb.outline.set_linewidth(0.6)
cb.ax.set_title(r'$E_{\max}$', fontsize=13, pad=12)
cb.ax.axhline(THRESHOLD, color='#8b7664', lw=0.8)
legend = fig.add_axes([0.849, 0.065, 0.145, 0.27])
legend.set_xlim(0, 1); legend.set_ylim(0, 1); legend.axis('off')
legend.plot(0.08, 0.88, marker=CHECK, ms=7.5, linestyle='none',
            markerfacecolor='none', markeredgecolor=CHECK_COLOR, markeredgewidth=1.1)
legend.text(0.19, 0.88, r'$E_{\max}<1/3$', fontsize=11.5, va='center', color='#43565e')
legend.text(0.08, 0.64, '\u2014', ha='center', va='center', color='#a4adb3', fontsize=12)
legend.text(0.19, 0.64, 'Not evaluated', fontsize=11, va='center', color='#68777d')
legend.text(0.19, 0.36, '27 / 29', color='#317b79', fontsize=14, weight='bold', va='center')
legend.text(0.19, 0.10, 'evaluated values\nbelow $1/3$', color='#68777d', fontsize=10.5, va='center', linespacing=1.4)
for ext in ['png', 'svg', 'pdf']:
    fig.savefig(OUT / f'fig-hotmap-v1.{ext}', dpi=450, facecolor='white')
plt.close(fig)
print('Verified: 29 evaluated, 27 below 1/3; labels rounded to four decimal places; colors and markers use original values.')
