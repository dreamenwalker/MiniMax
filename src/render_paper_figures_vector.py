"""Replot saved results in a muted blue / warm white / terracotta palette.

No fitting, no changes to historical result JSON. PDF is vector output; PNG is
only a preview. The manuscript heatmap includes four archived neon extensions;
the corrected natural-neon beta_a model is adopted (2026-10-29).
Run from anywhere: python src/render_paper_figures_vector.py
"""
from pathlib import Path
import sys
import json
import hashlib
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'PAPER/latex_template/figures'
LOG=ROOT/'results/2026-10-20_figure_style'
AUDIT=ROOT/'results/2026-10-20_source_gap_audit'
sys.path.insert(0,str(ROOT/'TAPPS'))
from thermophysicalPairProperties import ThermophysicalPairProperties
from run_binosi_comparison import BINOSI_PARAMS,binosi_eval
from run_zhang_comparison import ZHANG_PARAMS,zhang_eval

BLUE='#567D91'
PALE_BLUE='#CCDDE6'
WHITE='#F7F4EE'
BRICK='#B65337'
TAN='#BC956A'
SAGE='#738D86'
MISSING='#ECECEC'
INK='#252B2E'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
    'axes.labelsize':10,'axes.titlesize':11,'axes.edgecolor':'#687078',
    'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'grid.color':'#D8DEE1','grid.alpha':.6,'grid.linewidth':.5,
    'legend.frameon':False,'savefig.facecolor':'white',
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
OUTPUTS=[]


def read(path: Path) -> dict:
    raw=path.read_bytes()
    for encoding in ['utf-8-sig','gb18030']:
        try:
            return json.loads(raw.decode(encoding))
        except UnicodeDecodeError:
            continue
    raise UnicodeError(str(path))


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png','svg']:
        target=path.with_suffix('.'+ext)
        fig.savefig(target,dpi=220,bbox_inches='tight',facecolor='white')
        OUTPUTS.append(str(target.relative_to(ROOT)))
    plt.close(fig)


DATA_ROOT=ROOT/'dataset'
CSV_FILES=list(DATA_ROOT.rglob('*.csv'))


def load_reference(dname: str) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    meta=read(ROOT/'results/2026-07-15_all_gases_literature'/dname/'summary.json')
    name=Path(meta['file']).name
    cands=[f for f in CSV_FILES if f.name.lower()==name.lower()]
    for f in cands:
        for enc in ['utf-8-sig','gb18030']:
            try:
                a=np.loadtxt(f,delimiter=',',skiprows=1,encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if a.shape==(meta['data_points'],3):
            return tuple(a.T)
    raise FileNotFoundError(dname+' '+name)


def cached_residual(dname: str) -> tuple[np.ndarray,np.ndarray,float]:
    folder='2026-08-20_cap_refit' if dname in ['Kr_Kr','Ne_NE20_C'] else '2026-08-20_bestofk_paper'
    par=read(ROOT/'results'/folder/dname/'parameters.json')
    T,y,u=load_reference(dname)
    x=2*(np.log(T)-np.log(par['T_min']))/(np.log(par['T_max'])-np.log(par['T_min']))-1
    p=np.array(par['mm_coefficients']['p']);h=np.r_[0.,par['mm_coefficients']['h']]
    # Original forward recurrence, preserving saved-result arithmetic.
    def cheby(c: np.ndarray) -> np.ndarray:
        value=np.full_like(x,c[0]);a=np.ones_like(x);b=x
        if len(c)>1:value=value+c[1]*x
        for k in range(2,len(c)):
            d=2*x*b-a;value=value+c[k]*d;a,b=b,d
        return value
    pred=cheby(p)/(1+cheby(h))
    r=(pred-y)/u
    return T,r,float(np.max(np.abs(r)))


PAPER=read(ROOT/'results/2026-08-20_bestofk_paper.json')
PAPER_BY_NAME={r['dname']:r for r in PAPER}
GASES=['He3','He4','Ne','Ar','Kr']
PROPS=['B','C','D','beta_a','C_beta','B_eps','C_eps']
GAS_LABELS=[r'$^3$He',r'$^4$He','Ne','Ar','Kr']
PROP_LABELS=[r'$B_\rho$',r'$C_\rho$',r'$D_\rho$',r'$\beta_a$',r'$C_\beta$',r'$B_\varepsilon$',r'$C_\varepsilon$']
VERIFICATION=[]


def heatmap(exploratory: bool=False) -> None:
    values=np.full((7,5),np.nan)
    for row in PAPER:
        values[PROPS.index(row['coef']),GASES.index(row['gas'])]=row['mm']
    changed=[]
    # Adopted on 2026-10-25: four new neon combinations, all styled uniformly.
    if not exploratory:
        for name,prop in [('Ne_Crho_natural','C'),('Ne_Drho_average_mass','D'),
                          ('Ne_RTgamma_natural','C_beta')]:
            r=read(AUDIT/name/'stable_extension/summary.json')
            i,j=PROPS.index(prop),2
            values[i,j]=r['Emax'];changed.append((i,j))
        r=read(ROOT/'results/2026-10-25_neon_Beps/Ne_Beps_natural/stable_extension/summary.json')
        values[PROPS.index('B_eps'),2]=r['Emax']
    if not exploratory:
        r=read(ROOT/'PAPER/latex_template/supplementary/neon_extension/Ne_beta_corrected/summary.json')
        values[PROPS.index('beta_a'),2]=r['Emax']
    if exploratory:
        for r in read(AUDIT/'stable_extension_summary.json')['results']:
            prop={'C_rho':'C','D_rho':'D','RT*gamma_a':'C_beta','beta_a':'beta_a'}[r['quantity']]
            i,j=PROPS.index(prop),2
            values[i,j]=r['Emax'];changed.append((i,j))
    # Keep the existing logarithmic scale; Emax=1 is warm white, larger values red.
    norm=LogNorm(vmin=1e-4,vmax=3)
    middle=float(norm(1.))
    cmap=LinearSegmentedColormap.from_list('muted_blue_white_terracotta',
        [(0,PALE_BLUE),(middle,WHITE),(1,BRICK)])
    cmap.set_bad(MISSING)
    fig,ax=plt.subplots(figsize=(9.4,4.8))
    fig.subplots_adjust(left=.19,right=.85,bottom=.12,top=.90)
    im=ax.pcolormesh(np.arange(6)-.5,np.arange(8)-.5,np.ma.masked_invalid(values),
                    cmap=cmap,norm=norm,shading='flat',edgecolors='white',linewidth=1.2,
                    rasterized=False)
    ax.set_xlim(-.5,4.5);ax.set_ylim(6.5,-.5)
    ax.xaxis.tick_top();ax.set_xticks(range(5),GAS_LABELS)
    labels=PROP_LABELS.copy()
    labels[4]=r'$RT\gamma_a$'
    ax.set_yticks(range(7),labels)
    ax.tick_params(axis='both',which='both',length=0,pad=10)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.set_xticks(np.arange(-.5,5,1),minor=True)
    ax.set_yticks(np.arange(-.5,7,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.6,alpha=1)
    for i in range(7):
        for j in range(5):
            v=values[i,j]
            label='—' if not np.isfinite(v) else (f'{v:.2g}' if v<.001 else f'{v:.3f}')
            if exploratory and (i,j) in changed:label+='*'
            if exploratory and (i,j)==(2,2):label+='†'
            ax.text(j,i,label,ha='center',va='center',fontsize=10,
                    fontweight='normal' if not np.isfinite(v) else 'semibold',
                    color='#999999' if not np.isfinite(v) else INK)
            if np.isfinite(v) and v>1:
                ax.plot(j+.36,i-.31,'^',ms=4,color=INK,clip_on=False)
            if exploratory and (i,j) in changed:
                ax.add_patch(Rectangle((j-.49,i-.49),.98,.98,fill=False,lw=1.2,edgecolor=BRICK))
    for center,label in [(1,'Density'),(3.5,'Acoustic'),(5.5,'Dielectric')]:
        ax.text(-.18,1-(center+.5)/7,label,rotation=90,ha='center',va='center',
                transform=ax.transAxes,fontsize=10,fontweight='medium')
    cax=fig.add_axes([.88,.34,.023,.42])
    cb=fig.colorbar(im,cax=cax,ticks=[1e-4,1e-3,1e-2,.1,1,3])
    cb.solids.set_rasterized(False)
    cb.ax.set_title(r'$E_{\max}$',fontsize=10,pad=10)
    cb.ax.set_yticklabels([r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$','0.1','1','3'])
    cb.minorticks_off();cb.outline.set_linewidth(.6)
    fig.text(.865,.25,'▲  $E_{\\max}>1$',fontsize=8)
    fig.text(.865,.20,'—  Not evaluated',fontsize=8,color='#737373')
    if exploratory:
        fig.text(.19,.04,'* Exploratory fit with revised initialization/search; † average-mass approximation.',fontsize=8)
        fig.text(.19,.005,'Current paper results and new fits use different protocols; this is a coverage preview.',fontsize=8,color='#6A6A6A')
    path=AUDIT/'fig3_heatmap_candidate' if exploratory else FIG/'fig3_heatmap'
    save(fig,path)


def representative_residuals() -> None:
    cases=[('Kr_Kr',r'Kr $B_\varepsilon$'),('He3_He3_B',r'$^3$He $B_\rho$'),
           ('He3_He3_C',r'$^3$He $C_\rho$'),('Ne_NE20_C',r'Ne $C_\varepsilon$')]
    fig,axes=plt.subplots(2,2,figsize=(10.4,6.7),layout='constrained')
    for k,(ax,(name,title)) in enumerate(zip(axes.flat,cases)):
        T,r,e=cached_residual(name)
        expected=PAPER_BY_NAME[name]['mm']
        assert np.isclose(e,expected,rtol=1e-8,atol=1e-10),(name,e,expected)
        VERIFICATION.append(dict(figure='fig5_residuals',dataset=name,Emax=e,expected=expected))
        ax.axhline(0,color='#9CA8AE',lw=.65)
        ax.semilogx(T,r,'o',ms=3.5,color=BRICK if e>1 else BLUE,mec='white',mew=.3)
        ax.set_xlabel('$T$ (K)');ax.set_ylabel(r'$(\hat{Y}-Y)/u$')
        text=f'{e:.1e}' if e<.001 else f'{e:.3f}'
        ax.set_title(f'({chr(97+k)}) {title}   $E_{{\\max}}={text}$',loc='left')
        ax.set_ylim(-2.2,2.2);ax.grid(True)
    save(fig,FIG/'fig5_residuals')


def published_residuals() -> None:
    expected=read(ROOT/'results/residual_comparison_published/summary.json')
    cache=LOG/'published_residual_arrays.json'
    cache_rows=read(cache) if cache.exists() else {}
    deep_blue, orange, light_green, gray = '#3568A4', '#CF574B', '#91AE80', '#C4C4C4'
    fig,axes=plt.subplots(1,2,figsize=(7.4,3.05),layout='constrained')
    for ax,key,dname,title in zip(axes,['He3_B','He4_B'],['He3_He3_B','He4_He4_B'],[r'$^3$He $B_\rho$',r'$^4$He $B_\rho$']):
        T,y,u=load_reference(dname)
        _,r,e=cached_residual(dname)
        assert np.isclose(e,expected[key]['ours_rmax'],rtol=1e-8)
        ax.axhline(0,color='#9CA8AE',lw=.6)
        ax.semilogx(T,r,'*',ms=3.3,color=deep_blue,mec='none',zorder=5,label='This work')
        m=(T>=2)&(T<=3000)
        rb=(binosi_eval(T[m],BINOSI_PARAMS[key])-y[m])/u[m]
        assert np.isclose(np.max(np.abs(rb)),expected[key]['binosi_rmax'],rtol=1e-8)
        ax.semilogx(T[m],rb,'s',ms=1.8,color=orange,mfc='none',mew=.55,label='Binosi et al.')
        if key in ZHANG_PARAMS:
            m=(T>=ZHANG_PARAMS[key]['valid_T'][0])&(T<=ZHANG_PARAMS[key]['valid_T'][1])
            rz=(zhang_eval(T[m],ZHANG_PARAMS[key])-y[m])/u[m]
            assert np.isclose(np.max(np.abs(rz)),expected[key]['zhang_rmax'],rtol=1e-8)
            ax.semilogx(T[m],rz,'v',ms=2.1,color=gray,mfc='none',mec='#999999',mew=.55,label='Zhang et al.')
        if key in cache_rows:
            Th=np.array(cache_rows[key]['T']);rh=np.array(cache_rows[key]['r'])
        else:
            pp=ThermophysicalPairProperties(str(ROOT/'TAPPS/data'/f'{key[:3]}_phase_shift_data.json.bz2'))
            m=(T>=pp.Tmin)&(T<=pp.Tmax)
            Th=T[m];rh=(np.array([pp.B(float(t)) for t in Th])-y[m])/u[m]
            cache_rows[key]=dict(T=Th.tolist(),r=rh.tolist())
        assert np.isclose(np.max(np.abs(rh)),expected[key]['hg_rmax'],rtol=1e-8)
        ax.semilogx(Th,rh,'o',ms=2,color=light_green,mec='none',label='H&G')
        VERIFICATION.append(dict(figure='fig_residuals_published',dataset=key,all_metrics_match=True))
        ax.set_ylim(-1.05,1.15);ax.set_xlim(.4,3500)
        ax.set_yticks(np.linspace(-1,1,9))
        ax.set_title(title,loc='left',fontsize=9.5,fontweight='normal')
        ax.set_xlabel('$T$ (K)');ax.set_ylabel(r'$r=(\hat{Y}-Y)/u$')
        ax.tick_params(labelsize=9)
        ax.grid(True)
        ax.legend(fontsize=9.5,loc='upper left' if key=='He3_B' else 'upper right',
                  borderaxespad=.35,handlelength=1.1,handletextpad=.4,
                  borderpad=.25,labelspacing=.12,markerscale=2)
    cache.write_text(json.dumps(cache_rows,indent=2),encoding='utf-8')
    save(fig,FIG/'fig_residuals_published')


def comparison_bars() -> None:
    supplementary=(FIG.parent/'supplementary.tex').read_text(encoding='utf-8-sig')
    table=supplementary.split(r'\label{tab:five_method_benchmark}',1)[1].split(r'\end{tabular}',1)[0]
    groups={r'\textsuperscript{3}He':r'$^{3}$He',r'\textsuperscript{4}He':r'$^{4}$He',
            'Ne':'Ne','Ar':'Ar','Kr':'Kr'}
    rows={}
    for line in table.splitlines():
        header=re.fullmatch(r'\\multirow\{\d+\}\{\*\}\{(.+)\}',line.strip())
        if header:
            gas=groups[header[1]]
            rows[gas]=[]
        elif line.lstrip().startswith('&'):
            _,coefficient,_,_,_,_,su,minimax=(cell.strip() for cell in line.split('&'))
            rows[gas].append((coefficient,float(su),float(minimax.removesuffix(r'\\').strip())))
    assert [len(rows[gas]) for gas in groups.values()]==[7,7,7,4,4]

    fig,axes=plt.subplots(2,1,sharey=True,figsize=(7.25,5.0),layout='constrained')
    panels=(list(groups.values())[:2],list(groups.values())[2:])
    for ax,panel in zip(axes,panels):
        positions=[]
        labels=[]
        start=0
        for gas in panel:
            coefficients,su,minimax=zip(*rows[gas])
            x=start+np.arange(len(coefficients))
            ax.bar(x-.19,su,width=.36,color='#C9D3DA',label='Su et al.')
            ax.bar(x+.19,minimax,width=.36,color='#32649A',label='Minimax (this work)')
            ax.text(np.mean(x),-.21,gas,transform=ax.get_xaxis_transform(),
                    ha='center',va='top',fontsize=11,fontweight='semibold')
            positions.extend(x)
            labels.extend(coefficients)
            start=x[-1]+1.65
        ax.set_xticks(positions,labels,fontsize=10)
        ax.tick_params(axis='x',length=0,pad=4)
        ax.tick_params(axis='y',labelsize=10)
        ax.set(yscale='log',ylim=(8e-5,3),ylabel=r'$E_{\max}$',
               xlim=(positions[0]-.65,positions[-1]+.65))
        ax.grid(axis='y');ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles[:2],labels[:2],loc='outside upper center',ncol=2,fontsize=11)
    save(fig,FIG/'fig_su_comparison')


def extension_diagnostics() -> None:
    for sf in AUDIT.glob('Ne*/stable_extension/summary.json'):
        meta=read(sf);folder=sf.parent;par=read(folder/'parameters.json')
        T,y,u,pred,r=np.loadtxt(folder/'residuals.csv',delimiter=',',skiprows=1).T
        Td=np.geomspace(T.min(),T.max(),2500)
        x=2*(np.log(Td)-np.log(par['T_min']))/(np.log(par['T_max'])-np.log(par['T_min']))-1
        den=np.polynomial.chebyshev.chebval(x,np.r_[1.,par['h']])
        yd=np.polynomial.chebyshev.chebval(x,par['p'])/den
        fig,axes=plt.subplots(3,1,figsize=(7.2,7.8),sharex=True,layout='constrained')
        axes[0].plot(Td,yd,color=BLUE,lw=1.5,label='Exploratory fit')
        axes[0].errorbar(T,y,yerr=u,fmt='.',color=TAN,ecolor='#D4BEA6',ms=3,elinewidth=.6,label='Reference (k=1)')
        axes[0].set_yscale('symlog',linthresh=max(float(np.median(np.abs(y))),1))
        axes[0].set_ylabel(meta['quantity']+'\n['+meta['unit']+']');axes[0].legend(fontsize=8)
        axes[0].set_title(sf.parents[1].name+f"; $E_{{\\max}}={meta['Emax']:.4g}$",loc='left')
        axes[1].plot(T,r,'.-',color=BLUE,ms=3,lw=.7)
        for v in [-1,1]:axes[1].axhline(v,color=BRICK,lw=.7,ls='--')
        axes[1].axhline(0,color='#9CA8AE',lw=.6);axes[1].set_ylabel(r'$(\hat{Y}-Y)/u$')
        axes[2].plot(Td,den,color=SAGE,lw=1.5);axes[2].set_yscale('log')
        axes[2].set_ylabel('Positive denominator');axes[2].set_xlabel('$T$ (K)')
        for ax in axes:ax.set_xscale('log');ax.grid(True)
        save(fig,folder/'plot_diagnostics')


if __name__=='__main__':
    LOG.mkdir(exist_ok=True)
    heatmap();representative_residuals();published_residuals();comparison_bars()
    heatmap(exploratory=True);extension_diagnostics()
    record=dict(palette=dict(blue=BLUE,pale_blue=PALE_BLUE,warm_white=WHITE,terracotta=BRICK,
                 tan=TAN,sage=SAGE,missing=MISSING),outputs=OUTPUTS,verification=VERIFICATION,
                 source_data_sha256=hashlib.sha256((ROOT/'results/2026-08-20_bestofk_paper.json').read_bytes()).hexdigest(),
                 note='No fitting. Manuscript heatmap includes four archived neon extensions; original 25 results unchanged.')
    (LOG/'summary.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Rendered',len(OUTPUTS)//3,'figures; PDF/PNG/SVG each. Saved-result checks passed.')
