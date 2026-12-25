"""Draw the 29 paired comparisons, checking both series against the supplied PDF."""
import argparse
from pathlib import Path
import re
import sys
import numpy as np
import openpyxl
from PyPDF2 import PdfReader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

sys.stdout.reconfigure(encoding='utf-8')
root = Path(__file__).resolve().parents[1]
out = root / 'figures'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workbook", type=Path, help="Excel workbook with the 29 minimax results")
parser.add_argument("pdf", type=Path, help="Reference comparison figure in PDF format")
parser.add_argument("supplement", type=Path, help="LaTeX source containing the comparison table")
parser.add_argument("--sheet", help="Results worksheet name (defaults to the active sheet)")
args = parser.parse_args()
source = args.pdf
book = openpyxl.load_workbook(args.workbook, data_only=True)
sheet = book[args.sheet] if args.sheet else book.active
ours = {(g, k): new for g, k, old, new in list(sheet.values)[1:]}
su = {}
table = args.supplement.read_text(encoding='utf8').split('Su et al. & Minimax')[1].split(r'\bottomrule')[0]
for line in table.splitlines():
    if line.startswith(r'\multirow'):
        gas = next(g for g,token in [('³He','{3}He'),('⁴He','{4}He'),('Ar','{Ar}'),('Kr','{Kr}'),('Ne','{Ne}')] if token in line)
    if line.strip().startswith('&') and line.count('&') == 7:
        cells = [c.strip() for c in line.split('&')]
        coeff = cells[1].strip('$').replace('_','').replace(r'\rho','ρ').replace(r'\beta','β').replace(r'\gamma','γ').replace(r'\varepsilon','ε')
        su[gas,coeff] = float(cells[-2])

order = 'KrBε ArBε Krβa ³HeBε ⁴HeBε Neβa KrCρ ⁴HeBρ ⁴HeCρ ³Heβa ³HeBρ KrBρ ⁴Heβa ³HeCε Arβa ArCε NeBρ ⁴HeCε ArBρ ³HeCρ ⁴HeDρ NeCε ³HeDρ NeBε NeCρ NeDρ ³HeRTγa ⁴HeRTγa NeRTγa'.split()
original = [(s[:3],s[3:]) if s[0] in '³⁴' else (s[:2],s[2:]) for s in order]
assert len(original) == 29 and set(original) == set(ours) == set(su)
stream = PdfReader(source).pages[0].get_contents().get_data().decode('latin1')
ticks = [float(v) for v in re.findall(r'52\.2 ([0-9.]+) m\s+901\.19952 [0-9.]+ l',stream)][1:7]
step = (ticks[-1]-ticks[0])/5
heights = [10**((float(v)-ticks[0])/step-4) for v in re.findall(r'[\d.]+ -54\d+\.\d+ m\s+[\d.]+ -54\d+\.\d+ l\s+[\d.]+ ([\d.]+) l',stream)]
assert len(heights) == 58
np.testing.assert_allclose(heights, [d[k] for d in [su,ours] for k in original], rtol=1e-6,atol=0)
wins = sum(ours[k] < su[k] for k in original)
assert wins == 27 and not any(ours[k]==su[k] for k in original)
gas_labels = {'³He':r'$^{3}$He','⁴He':r'$^{4}$He','Ne':'Ne','Ar':'Ar','Kr':'Kr'}
coeff_labels = {'Bρ':r'$B_\rho$','Cρ':r'$C_\rho$','Dρ':r'$D_\rho$','βa':r'$\beta_a$','RTγa':r'$RT\gamma_a$','Bε':r'$B_\varepsilon$','Cε':r'$C_\varepsilon$'}
ink, blue, grey = '#252B2E', '#567D91', '#D5DDE0'
plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','pdf.fonttype':42,
                     'svg.fonttype':'none','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,
                     'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False})

def draw(grouped):
    fig = plt.figure(figsize=(908.4/72,354/72),facecolor='white')
    left, right, bottom, top = .067, .987, (.152 if grouped else .192), .855
    ax = fig.add_axes([left,bottom,right-left,top-bottom])
    keys, groups, positions = [], [], []
    if grouped:
        for j,gas in enumerate(gas_labels):
            subset = [(gas,c) for c in coeff_labels if (gas,c) in su]
            start = len(keys)+.56*j
            positions.extend(start+np.arange(len(subset)))
            groups.append((gas,start,start+len(subset)-1))
            keys.extend(subset)
    else:
        keys = original
        positions = np.arange(len(keys))
    x = np.array(positions)
    ax.set_yscale('log')
    ax.set_ylim(6.4e-5,3.6)
    ax.set_xlim(-.76,x[-1]+.76)
    ax.set_axisbelow(True)
    ax.grid(axis='y',which='major',color='#DAE2E6',linewidth=.65)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(LogLocator(base=10,subs=[2,5],numticks=40))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis='y',labelsize=12,pad=5,length=3.2,width=.7)
    ax.tick_params(axis='y',which='minor',length=1.9,width=.5)
    ax.tick_params(axis='x',length=0,pad=6,labelsize=10)
    ax.set_ylabel(r'$E_{\max}$',fontsize=12,labelpad=7)
    for spine in ['bottom','left']:
        ax.spines[spine].set_color('#7F8D94')
        ax.spines[spine].set_linewidth(.7)
    for d,shift,col in [(su,-.191,grey),(ours,.191,blue)]:
        ax.bar(x+shift,[d[k] for k in keys],width=.362,color=col,linewidth=0,zorder=3)
    trans=blended_transform_factory(ax.transData,ax.transAxes)
    if grouped:
        ax.set_xticks(x,[coeff_labels[k[1]] for k in keys])
        for j,(g,a,b) in enumerate(groups):
            if j:
                ax.axvline(a-.78,lw=.8,color='#BBC9CE',zorder=1)
            ax.plot([a-.43,b+.43],[-.103,-.103],transform=trans,color='#BFCED4',lw=.75,clip_on=False)
            ax.text((a+b)/2,-.145,gas_labels[g],transform=trans,ha='center',va='center',fontsize=12,weight='semibold')
    else:
        ax.set_xticks(x,[gas_labels[g]+' '+coeff_labels[c] for g,c in keys],rotation=60,ha='right',rotation_mode='anchor')
    fig.legend(handles=[Patch(facecolor=grey,label='Su et al. (2026)'),Patch(facecolor=blue,label='Minimax (this work)')],
               frameon=False,ncol=2,loc='center left',bbox_to_anchor=(left,.937),fontsize=11,
               borderaxespad=0,borderpad=0,handlelength=1.65,columnspacing=1.8,handletextpad=.6)
    stat=fig.text(right,.936,f'{wins} of {len(keys)} datasets ({wins/len(keys):.1%})',ha='right',va='center',fontsize=12.5,weight='bold',color='#365F75')
    offset=stat.get_window_extent(fig.canvas.get_renderer()).x0/fig.bbox.width
    fig.text(offset-.006,.936,r'Minimax yields lower $E_{\max}$ on',ha='right',va='center',fontsize=11)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for t in ax.get_xticklabels()+[t for t in ax.get_yticklabels() if ax.get_ylim()[0]<=t.get_position()[1]<=ax.get_ylim()[1]]+fig.texts+[ax.yaxis.label]:
        bb=t.get_window_extent(renderer)
        assert bb.x0>=0 and bb.y0>=0 and bb.x1<fig.bbox.width and bb.y1<fig.bbox.height,(t.get_text(),bb)
    stem='fig_su_comparison_29' if grouped else 'fig_su_comparison_29_original_order'
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'{stem}.{ext}',dpi=450,facecolor='white')
    plt.close(fig)

out.mkdir(exist_ok=True)
draw(True)
draw(False)
print('All 58 values checked against the reference PDF. Lower Minimax Emax:',wins,'/ 29.')
