"""RSDH approximation 3 and experimental OB analog, no parameter fit.
Exact mixed ERI, fixed published parameters, matched HF/RSH Fock controls.
"""
import argparse, csv, json, os, traceback, types
from pathlib import Path
import numpy as np
from pyscf import gto, scf, dft, mp, fci, cc, ao2mo, lib
import pycmf
from pycmf.mol.obdh import ROBDH,UOBDH
from pycmf.mol.integrals import IncoreInts

K=627.5094740631
C='GGA_C_PBE_ERF_GWS'
GLOBAL='0.53*HF + 0.47*B88, 0.73*LYP'
LC='0.53*SR_HF(0.3) + LR_HF(0.3) + 0.47*ITYH, 0.73*LYP'
RS=LC+' + 0.27*GGA_C_LYPR'
def scf_run(mf,dm=None):
    mf.conv_tol=1e-11; mf.conv_tol_grad=1e-7;mf.max_cycle=150
    mf.kernel(dm0=dm)
    if not mf.converged: raise RuntimeError('SCF not converged')
    return mf

def eris(mol,w,l):
    full=mol.intor('int2e',aosym='s8')
    if l==1: return full
    with mol.with_range_coulomb(w): lr=mol.intor('int2e',aosym='s8')
    return l*full+(1-l)*lr

def cached_jk(mf,cache):
    def jk(mol=None,dm=None,hermi=1,with_j=True,with_k=True,omega=None):
        k=float(omega or 0)
        if k not in cache:
            with mf.mol.with_range_coulomb(k): cache[k]=mf.mol.intor('int2e',aosym='s8')
        return scf.hf.dot_eri_dm(cache[k],dm,hermi,with_j,with_k)
    mf.get_jk=jk;mf.direct_scf=False

def make_ref(hf,w,l,dm,cache):
    ref=(dft.UKS if isinstance(hf,scf.uhf.UHF) else dft.RKS)(hf.mol)
    ref.xc=f'{l:.16g}*SR_HF({w:g}) + LR_HF({w:g}) + {1-l:.16g}*GGA_X_PBE_ERF_GWS, {C}'
    ref.grids.level=4
    if l:
        # Kalai-Toulouse approx 3: subtract lambda^2 sr correlation at mu/sqrt(lambda).
        ni=ref._numint
        orig=ni.eval_xc_eff
        def eval_xc_eff(self,xc_code,rho,deriv=1,omega=None,xctype=None,verbose=None,spin=None):
            a=orig(xc_code,rho,deriv,omega,xctype,verbose,spin)
            b=orig(C,rho,deriv,w/np.sqrt(l),'GGA',verbose,spin)
            return [None if x is None else x-l*l*y for x,y in zip(a,b)]
        ni.eval_xc_eff=types.MethodType(eval_xc_eff,ni)
    cached_jk(ref,cache)
    return scf_run(ref,dm)

class MixedMixin:
    def get_hf(self): return self._scf
    def get_reference(self,dm,h1e,vhf,fock_hf,e_hf): return fock_hf,e_hf,1.
    def ao2mo(self):
        if self._ints is None:
            self._ints=IncoreInts(self)
            self._ints._eri=ao2mo.restore(4,self.mixed_eri,self.mol.nao_nr())
        return self._ints
class R(MixedMixin,ROBDH): pass
class U(MixedMixin,UOBDH): pass

def mixed_mp2(ref,eri):
    # Independent explicit MO transform (not the PySCF MP2 factory, which
    # may recreate its reference and discard the custom AO cache).
    c=np.asarray(ref.mo_coeff);e=np.asarray(ref.mo_energy);o=np.asarray(ref.mo_occ)
    restricted=c.ndim==2
    if restricted:c=c[None];e=e[None];o=o[None]
    def block(x,y):
        i=c[x][:,o[x]>0];a=c[x][:,o[x]==0];j=c[y][:,o[y]>0];b=c[y][:,o[y]==0]
        if min(i.shape[1],a.shape[1],j.shape[1],b.shape[1])==0:return 0.
        g=ao2mo.incore.general(eri,(i,a,j,b),compact=False).reshape(i.shape[1],a.shape[1],j.shape[1],b.shape[1])
        d=(e[x][o[x]>0,None]-e[x][None,o[x]==0])[:,:,None,None]+(e[y][o[y]>0,None]-e[y][None,o[y]==0])[None,None,:,:]
        if restricted:return float(np.sum(g*(2*g-g.swapaxes(1,3))/d))
        if x==y:return float(.5*np.sum(g*(g-g.swapaxes(1,3))/d))
        return float(np.sum(g*g/d))
    return block(0,0) if restricted else block(0,0)+block(1,1)+block(0,1)

def metrics(obj):
    e=np.asarray(obj.mo_energy)
    occ=np.asarray(obj.mo_occ)
    if e.ndim==1:e=e[None,:];occ=occ[None,:]
    gap=min((float(np.min(a[b==0])-np.max(a[b>0])) for a,b in zip(e,occ) if np.any(b>0) and np.any(b==0)),default=np.nan)
    s2=float(obj.spin_square()[0]) if hasattr(obj,'spin_square') else np.nan
    return gap,s2

def evaluate(mol,unrestricted,dm,methods):
    hf=(scf.UHF if unrestricted else scf.RHF)(mol);hf=scf_run(hf,dm)
    cache={0.:mol.intor('int2e',aosym='s8')}
    hf._eri=cache[0.]
    out={}
    def record(name,e,ref,ok=True,ec=None,**extra):
        gap,s2=metrics(ref)
        out[name]=dict(e=float(e),ok=bool(ok),gap=gap,s2=s2,ec=ec,**extra)
    if 'fci' in methods:
        # exact one- or two-electron full Coulomb using restricted spatial orbitals
        rhf=scf_run(scf.ROHF(mol) if mol.spin else scf.RHF(mol))
        solver=fci.FCI(rhf);solver.conv_tol=1e-10
        e,ci=solver.kernel()
        record('fci',e,rhf,solver.converged)
    record('hf',hf.e_tot,hf)
    if 'ccsd_t' in methods:
        obj=cc.CCSD(hf);obj.conv_tol=1e-10;obj.conv_tol_normt=1e-7
        obj.kernel()
        et=obj.ccsd_t() if obj.converged else 0.
        record('ccsd_t',obj.e_tot+et,hf,obj.converged)
    if 'mp2' in methods:
        ec=float(mp.MP2(hf).kernel(with_t2=False)[0]);record('mp2',hf.e_tot+ec,hf,ec=ec)
    if 'obmp2' in methods:
        try:
            o=pycmf.OBMP2(hf,max_cycle=150,conv_tol=1e-10,conv_tol_grad=1e-7);o.kernel()
            record('obmp2',o.e_tot,o,o.converged,ec=float(o.e_tot-hf.e_tot))
        except Exception as e: out['obmp2']={'ok':False,'error':repr(e)}
    for key,xc,w in [('obdh',GLOBAL,None),('lc_obdh',LC,None),('rs_obdh',RS,.3)]:
        if key not in methods: continue
        try:
            o=pycmf.OBDH(hf,xc=xc,ac=.27,omega_corr=w,grids_level=4,max_cycle=150,conv_tol=1e-10,conv_tol_grad=1e-7)
            cached_jk(o.get_ks(),cache);o.kernel()
            record(key,o.e_tot,o,o.converged,ec=float(o.e_tot-o.e_ref))
        except Exception as e:out[key]={'ok':False,'error':repr(e)}
    for w,l,key in [(0.5,0.,'rsh'),(.46,.58,'rsdh'),(.46,1.,'full')]:
        if key not in methods:continue
        try:
            ref=make_ref(hf,w,l,hf.make_rdm1(),cache)
            eri=eris(mol,w,l)
            if l==1: # verify exact HF endpoint including reference energy and density solution
                assert abs(ref.e_tot-hf.e_tot)<1e-7,(ref.e_tot,hf.e_tot)
            ec=mixed_mp2(ref,eri)
            record(key+'_mp2',ref.e_tot+ec,ref,ec=ec)
            obj=(U if unrestricted else R)(ref).set(xc=ref.xc,ac=1.,max_cycle=150,conv_tol=1e-10,conv_tol_grad=1e-7)
            obj.mixed_eri=eri
            initial=obj.build(*obj._init_orbitals())
            assert abs(initial.e_corr-ec)<1e-8,(initial.e_corr,ec)
            assert abs(initial.e_ref-ref.e_tot)<1e-8
            obj.kernel();record(key+'_ob',obj.e_tot,obj,obj.converged,ec=float(obj.e_tot-obj.e_ref),init_error=float(initial.e_corr-ec))
            if l==1 and 'obmp2' in out and out['obmp2']['ok'] and obj.converged:
                assert abs(obj.e_tot-out['obmp2']['e'])<1e-7
        except Exception as e:
            traceback.print_exc()
            if key+'_mp2' not in out:out[key+'_mp2']={'ok':False,'error':repr(e)}
            out[key+'_ob']={'ok':False,'error':repr(e)}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--system',required=True);p.add_argument('--r',type=float,required=True);p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=2);p.add_argument('--methods',default='hf,mp2,obmp2,obdh,lc_obdh,rs_obdh,rsh,rsdh,full,fci');p.add_argument('--unrestricted',action='store_true');a=p.parse_args();lib.num_threads(a.threads)
    s=a.system; r=a.r; cp=s in ('He2','Ne2','H2dimer'); atom={'He2':'He','Ne2':'Ne','H2':'H','H2+':'H','H2dimer':'H'}[s]; charge=int(s=='H2+'); spin=charge; unrestricted=a.unrestricted or spin>0
    parts={'dimer':[(atom,(0,0,0)),(atom,(0,0,r))]}
    if cp:parts['frag']=[(atom,(0,0,0)),('ghost-'+atom,(0,0,r))]
    if s=='H2dimer':
        # Parallel H2 monomers; exact same geometry and orientation, CP at each distance
        parts={'dimer':[('H',(0,0,-.37)),('H',(0,0,.37)),('H',(r,0,-.37)),('H',(r,0,.37))],
               'frag':[('H',(0,0,-.37)),('H',(0,0,.37)),('ghost-H',(r,0,-.37)),('ghost-H',(r,0,.37))]}
    results={}
    for part,geom in parts.items():
        mol=gto.M(atom=geom,basis='aug-cc-pvtz',charge=charge,spin=spin,verbose=0,max_memory=1800)
        dm=None
        if unrestricted and s=='H2' and r>=1.2:
            # symmetric separated-atom broken-spin guess using AO blocks
            idx=mol.aoslice_by_atom(); d=np.zeros((2,mol.nao_nr(),mol.nao_nr()))
            for i in range(2):
                lo,hi=idx[i,2:];v=np.zeros(mol.nao_nr());v[lo]=1.;v/=np.sqrt(v@mol.intor('int1e_ovlp')@v);d[i]=np.outer(v,v)
            dm=d
        methods=a.methods.split(',')
        if s in ('He2','Ne2'):methods=[m for m in methods if m not in ('fci','obmp2','mp2','obdh','lc_obdh','rs_obdh','full')]
        results[part]=evaluate(mol,unrestricted,dm,methods)
        print(s,r,part,json.dumps(results[part]),flush=True)
    rows=[]
    for name,d in results['dimer'].items():
        m=results.get('frag',{}).get(name,{})
        ok=d.get('ok',False) and (not cp or m.get('ok',False))
        rows.append(dict(system=s,r=r,unrestricted=bool(unrestricted),method=name,ok=ok,e=d.get('e'),frag=m.get('e'),cp_kcal=(d['e']-2*m['e'])*K if cp and ok else None,gap=d.get('gap'),s2=d.get('s2'),ec=d.get('ec'),init_error=d.get('init_error'),error=d.get('error',m.get('error',''))))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with (out/f'{s}_{r:g}_{int(bool(unrestricted))}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
