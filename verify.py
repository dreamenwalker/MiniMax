"""Replay archived node predictions and literature comparisons, without fitting."""
import csv,json,math
from pathlib import Path
import numpy as np
import mpmath as mp
from numpy.polynomial import chebyshev as ch
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'generated'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def load(name):
    d=ROOT/'datasets'/name
    T,Y,u=np.loadtxt(d/'reference.csv',delimiter=',',skiprows=1).T
    obj=read(d/'parameters.json')
    c=obj.get('mm_coefficients',obj)
    return T,Y,u,c['p'],[1,*c['h']]
def high(t,y,u,p,q):
    def series(a,x):
        b=c=mp.mpf(0)
        for v in a[:0:-1]: b,c=2*x*b-c+mp.mpf(v),b
        return mp.mpf(a[0])+x*b-c
    with mp.workdps(70):
        lo,hi=map(mp.log,[float(t.min()),float(t.max())])
        for T,Y,U in zip(t,y,u):
            x=2*(mp.log(float(T))-lo)/(hi-lo)-1
            val=series(p,x)/series(q,x)
            yield float(val),float((val-float(Y))/float(U))
def run():
    if not (ROOT / 'datasets/index.csv').is_file():
        raise SystemExit('Full verification requires the study archive. For the helium-3 example, run python run_experiment.py demo.')
    OUT.mkdir(exist_ok=True)
    rows=list(csv.DictReader((ROOT/'datasets/index.csv').open(encoding='utf-8-sig')))
    results=[];total=0
    for r in rows:
        key=r['id'];T,Y,u,p,q=load(key)
        assert (len(T),len(p)-1,len(q)-1)==tuple(int(r[i]) for i in ('N','P','Q'))
        assert min(u)>0 and min(T)>0 and np.isfinite([T,Y,u]).all()
        x=2*(np.log(T)-np.log(T.min()))/(np.log(T.max())-np.log(T.min()))-1
        if r['method']=='positive_denominator':
            pred,res=np.array(list(high(T,Y,u,p,q))).T
        else:
            pred=ch.chebval(x,p)/ch.chebval(x,q);res=(pred-Y)/u
        em=max(abs(res));target=float(r['Emax'])
        if not math.isclose(em,target,rel_tol=1e-5,abs_tol=1e-9):raise ValueError((key,em,target))
        roots=ch.chebroots(q)
        suspect=[float(np.exp(np.log(T.min())+(z.real+1)*np.log(T.max()/T.min())/2)) for z in roots if abs(z.imag)<1e-8 and abs(z.real)<=1]
        win=em<min(float(r[n]) for n in ['GPR','OLS','Su'])
        results.append([key,len(T),target,em,abs(target-em),int(em<=1/3),int(win),int(em<float(r['Su'])),len(suspect),'|'.join('%.10g'%t for t in sorted(suspect))])
        total+=len(T)
        np.savetxt(OUT/(key+'.csv'),np.c_[T,Y,u,pred,res],delimiter=',',header='T_K,Y,u,predicted,r',comments='',fmt='%.17g')
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('id N reported recomputed delta pass_third best_four better_than_Su possible_roots candidate_T_K'.split());w.writerows(results)
    stats=[sum(r[i] for r in results) for i in (5,6,7)]
    print(len(rows),total,stats,'max delta',max(r[4] for r in results),'possible denominator zeros:',[r[0] for r in results if r[8]])
    dest=OUT/'Table1.csv'
    with dest.open('w',newline='',encoding='utf-8-sig') as out:
        w=csv.writer(out);w.writerow('panel dataset n Tmin Tmax Binosi Zhang HG MM ratio'.split())
        values=list(csv.reader((ROOT/'comparison/Table1_check.csv').open(encoding='utf-8-sig')))[1:]
        assert len(values)==8
        for row in values:
            name=row[2];d=read(ROOT/'archive/results/2026-12-09_eight_residual_comparisons'/(name+'.json'))
            T,Y,u=[np.array(d[n]) for n in ['temperature','reference_values','standard_uncertainty']]
            vals={k:np.array(v,float) for k,v in dict(d['comparisons'],MM=d['our_predictions']).items()}
            mask=np.isfinite(list(vals.values())).all(axis=0)
            assert sum(mask)==int(row[4]) and np.array_equal(mask,d['common_mask'])
            errors={k:max(abs((v[mask]-Y[mask])/u[mask])) for k,v in vals.items()}
            ratio=min(errors[k] for k in d['comparisons'])/errors['MM']
            fields=[errors.get(n,'') for n in ['Binosi et al.','Zhang et al.','H&G','MM']]
            for a,b in zip(fields+[ratio],row[7:11]+[row[12]]):
                assert a==b=='' or math.isclose(a,float(b),rel_tol=1e-7)
            w.writerow([row[1],name,sum(mask),min(T[mask]),max(T[mask]),*fields,ratio])
    print('PASS: Table 1, eight shared grids')
if __name__=='__main__':run()
