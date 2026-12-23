"""Exploratory OB Hamiltonians with intrinsic doubles-amplitude equations.
No CI energy or externally added correction. Not a published BW-OB method.
"""
import argparse,json,time,traceback
from pathlib import Path
import numpy as np
from pyscf import lib, gto, scf, dft, mp, cc, ao2mo
import pycmf
from pycmf.mol.obmp2 import Intermediates
from pycmf.mol import bch
from pycmf.core.amplitudes import Block
from bench_upgrade import R,U,GLOBAL,cached_jk,make_ref,eris,mixed_mp2
from intrinsic_reference import mol_for,hf_for
from pycmf.mol import oodh
_ORIGINAL_BLOCK_GET=oodh._Blocks.get

def scf_ok(mf,dm=None):
    mf.conv_tol=1e-11;mf.conv_tol_grad=1e-7;mf.max_cycle=180
    mf.kernel(dm0=dm)
    if not mf.converged:raise RuntimeError('SCF failed')
    return mf

def broken_guess(m,sys):
    mini=gto.M(atom=m.atom,unit=m.unit,basis='sto-3g',charge=m.charge,spin=m.spin,verbose=0)
    labs=mini.ao_labels()
    # local minimal AO guess; both spin channels share Li 1s core.
    core=[i for i,x in enumerate(labs) if ' Li 1s' in x]
    val=[i for i,x in enumerate(labs) if ' H 1s' in x or ' Li 2s' in x or ' He 1s' in x]
    if sys=='HeH+':return None
    if sys=='H4':a,b=[val[0],val[3]],[val[1],val[2]]
    else:a,b=[val[0]],[val[1]]
    cross=gto.intor_cross('int1e_ovlp',m,mini);s=m.intor('int1e_ovlp')
    Q=np.linalg.solve(s,cross)
    dm=[]
    for ix in (core+a,core+b):
        v=Q[:,ix];ev,u=np.linalg.eigh(v.T@s@v);v=v@((u/np.sqrt(ev))@u.T);dm.append(v@v.T)
    return np.asarray(dm)

def install_oodh_eri_cache(mol,eri):
    # Identical AO integrals, cached exactly, not RI. One-point validation
    # separately checks original vs cached _Blocks.get.
    get0=_ORIGINAL_BLOCK_GET
    def get(self,s,pq,t,rs):
        if self._b is not None or self.mol is not mol:return get0(self,s,pq,t,rs)
        sel={'o':0,'v':1}
        cs=[self.orbs[s][sel[pq[0]]],self.orbs[s][sel[pq[1]]],self.orbs[t][sel[rs[0]]],self.orbs[t][sel[rs[1]]]]
        return ao2mo.incore.general(eri,cs,compact=False).reshape([c.shape[1] for c in cs])
    oodh._Blocks.get=get

def value(obj):
    return {'e':float(obj.e_tot),'ok':bool(obj.converged),'s2':float(obj.spin_square()[0]) if hasattr(obj,'spin_square') else 0.}



def rotate(a,mats):
    # axis k transforms from old to new coordinates.
    for m in mats: a=np.tensordot(a,m,axes=(0,0))
    return a

def solve_amplitudes(ints, f, n, mode, alpha=1., kappa=1.45):
    """Semicanonical MP1 / kappa / BW-s2 amplitudes of a reference Fock.
    BW occupied-space W is evaluated with the full same/opposite spin sum.
    Return amplitudes in original orbitals and the repartitioned Fock for BCH2.
    """
    ns=len(n); keys=[(0,0)] if ns==1 else [(0,0),(1,1),(0,1)]
    g={k:ints.ovov(*k) for k in keys}
    fv=[np.linalg.eigh(a[no:,no:]) for a,no in zip(f,n)]
    w=[np.zeros((no,no)) for no in n]
    # Transform virtual subspaces once.
    gv={k:rotate(v,[np.eye(n[k[0]]),fv[k[0]][1],np.eye(n[k[1]]),fv[k[1]][1]]) for k,v in g.items()}
    for cycle in range(150 if mode=='bw' else 1):
        fo=[np.linalg.eigh(a[:no,:no]+.5*alpha*z) for a,no,z in zip(f,n,w)]
        t={}
        for (x,y),v in gv.items():
            a,b=fo[x][1],fo[y][1]
            z=rotate(v,[a,np.eye(v.shape[1]),b,np.eye(v.shape[3])])
            dx=fo[x][0][:,None]-fv[x][0][None,:]
            dy=fo[y][0][:,None]-fv[y][0][None,:]
            den=dx[:,:,None,None]+dy[None,None,:,:]
            if den.size and np.max(den)>=-1e-12:
                raise RuntimeError('nonnegative or singular doubles gap')
            fac=(-np.expm1(-kappa*np.abs(den)))**2 if mode=='kappa' else 1.
            z=z*fac/den
            t[x,y]=rotate(z,[a.T,fv[x][1].T,b.T,fv[y][1].T])
        if mode!='bw':break
        nw=[np.zeros_like(z) for z in w]
        for x in range(ns):
            for y in range(ns):
                k=(min(x,y),max(x,y));a,b=t[k],g[k]
                if x>y:a,b=a.transpose(2,3,0,1),b.transpose(2,3,0,1)
                h=2*(2*b-b.swapaxes(1,3)) if ns==1 else 2*(b-b.swapaxes(1,3)) if x==y else 2*b
                z=lib.einsum('iajb,kajb->ik',a,h)
                nw[x]+=.5*(z+z.T)
        err=max([np.max(np.abs(a-b),initial=0.) for a,b in zip(nw,w)])
        if err<1e-10:
            w=nw;break
        w=[.5*(a+b) for a,b in zip(nw,w)]
    else:raise RuntimeError('BW amplitude equation not converged')
    if ns==1:
        z=t[0,0];blocks=[Block(0,0,z,True,scale_of=(z,1.)),Block(0,0,z,False)]
        ec=float(np.sum(z*(2*g[0,0]-g[0,0].swapaxes(1,3))))
    else:
        z=t[0,1];blocks=[Block(0,0,t[0,0],True),Block(1,1,t[1,1],True),Block(0,1,z,False),Block(1,0,z.transpose(2,3,0,1),False,transpose_of=z)]
        ec=sum(.5*np.sum(t[x,x]*(g[x,x]-g[x,x].swapaxes(1,3))) for x in range(2))+np.sum(t[0,1]*g[0,1])
    fp=[a.copy() for a in f]
    if mode=='bw':
        # Spin-orbital identity Tr(W)=4 E_c. Restricted channel is duplicated.
        assert abs(sum(np.trace(z) for z in w)*(2 if ns==1 else 1)-4*ec)<1e-7
        for a,no,z in zip(fp,n,w):a[:no,:no]+=.5*alpha*z
    return blocks,fp,float(ec),cycle+1

class Intrinsic:
    mode='stationary'
    alpha=1.
    kappa=1.45
    def build(self,mo_energy,mo_coeff,nocc):
        hf=self.get_hf();s=hf.get_ovlp();h=hf.get_hcore()
        dc=self._make_dm(mo_coeff,nocc);dm=self._pack(dc);vhf=self._get_hf_veff(hf,dm)
        f_ao=self._unpack(h+vhf);eref=hf.energy_elec(dm,h,vhf)[0]+hf.energy_nuc()
        f=[c.T@a@c for c,a in zip(mo_coeff,f_ao)]
        ints=self.ao2mo().update(mo_coeff,nocc)
        blocks,fp,ec,nit=solve_amplitudes(ints,f,nocc,'bw' if self.mode=='bw_original' else self.mode,self.alpha,self.kappa)
        if self.mode=='bw_original':fp=f
        v,c0,rdm=bch.correlation_potential(ints,blocks,fp,nocc,2,weight=self._occ)
        ebch=c0+self._occ*sum(np.trace(a[:n,:n]) for a,n in zip(v,nocc))
        if self.mode not in ('kappa','bw_original'):
            # Stationarity means BCH determinant expectation equals contraction.
            if abs(ebch-ec)>1e-7:raise RuntimeError(f'BCH energy consistency failure {ebch-ec}')
        fref,er,scale=self.get_reference(dm,h,vhf,f_ao,eref)
        fa=[a+scale*(s@c)@z@(s@c).T for a,c,z in zip(fref,mo_coeff,v)]
        im=Intermediates()
        im.e_ref=er;im.e_corr=scale*ebch;im.e_tot=er+scale*ebch;im.e_hf=eref
        im.dm_chan=dc;im.fock_ao=fa;im.fock_mo=[c.T@a@c for c,a in zip(mo_coeff,fa)]
        im.fock_hf=fp;im.v=v;im.c0=c0;im.rdm=rdm;im.blocks=blocks;im.nocc=list(nocc)
        self.inner_iterations=nit
        return im
class IR(Intrinsic,R): pass
class IU(Intrinsic,U): pass

def ob_run(ref,eri,mode):
    u=isinstance(ref,scf.uhf.UHF)
    cls=(IU if u else IR) if mode!='ob' else (U if u else R)
    o=cls(ref).set(xc=ref.xc if hasattr(ref,'xc') else GLOBAL,ac=1.,max_cycle=120,conv_tol=1e-10,conv_tol_grad=1e-7)
    o.mixed_eri=eri
    if mode!='ob':o.mode=mode
    o.kernel();d=value(o)
    d['ec']=float(o.e_corr);d['inner_iterations']=getattr(o,'inner_iterations',None)
    return d

def evaluate(m,sys,methods,unrestricted=False):
    eri=m.intor('int2e',aosym='s8');cache={0.:eri}
    hf=scf_ok(scf.UHF(m) if unrestricted else scf.RHF(m),broken_guess(m,sys) if unrestricted else None);hf._eri=eri
    install_oodh_eri_cache(m,eri)
    res={}
    def run(k,fn):
        if k not in methods:return
        t=time.monotonic()
        try:d=fn()
        except Exception as e:
            traceback.print_exc();d={'ok':False,'error':repr(e)}
        d['seconds']=time.monotonic()-t;res[k]=d
        print(k,json.dumps(d),flush=True)
    def cc_ref():
        c=cc.CCSD(hf);c.conv_tol=1e-10;c.conv_tol_normt=1e-7;c.kernel()
        return {'e':float(c.e_tot+c.ccsd_t()) if c.converged else float(c.e_tot),'ok':bool(c.converged)}
    run('ccsd_t',cc_ref)
    def mp2run():
        return dict(e=float(hf.e_tot+mp.MP2(hf).kernel(with_t2=False)[0]),ok=True)
    run('mp2',mp2run)
    def plain():
        o=pycmf.OBMP2(hf,max_cycle=120,conv_tol=1e-10,conv_tol_grad=1e-7);o.kernel();return value(o)
    run('obmp2',plain)
    for m0 in ('stationary','bw','bw_original','kappa'):
        run('full_'+m0,lambda m0=m0:ob_run(hf,eri,m0))
    gks=None
    if set(methods)&{'dh','obdh','oodh','lc_obdh','rs_obdh'}:
        gks=(dft.UKS if unrestricted else dft.RKS)(m);gks.xc=GLOBAL;gks.grids.level=4;cached_jk(gks,cache);scf_ok(gks,hf.make_rdm1())
    run('dh',lambda:dict(e=float(gks.e_tot+.27*mixed_mp2(gks,eri)),ok=True))
    def dh_obj(key,xc=GLOBAL,omega=None):
        o=pycmf.OBDH(hf,xc=xc,ac=.27,omega_corr=omega,grids_level=4,max_cycle=120,conv_tol=1e-10,conv_tol_grad=1e-7)
        cached_jk(o.get_ks(),cache);o.kernel();return value(o)
    from bench_upgrade import LC,RS
    run('obdh',lambda:dh_obj('obdh'))
    run('lc_obdh',lambda:dh_obj('lc_obdh',LC))
    run('rs_obdh',lambda:dh_obj('rs_obdh',RS,.3))
    def oo():
        o=pycmf.OODH(gks,xc=GLOBAL,ac=.27,grids_level=4,max_cycle=120,conv_tol=1e-9,conv_tol_grad=5e-7)
        cached_jk(o.get_ks(),cache);o.kernel();return value(o)
    run('oodh',oo)
    if any(k.startswith('rsdh_') for k in methods):
        ref=make_ref(hf,.46,.58,hf.make_rdm1(),cache);mix=eris(m,.46,.58)
        run('rsdh_mp2',lambda:dict(e=float(ref.e_tot+mixed_mp2(ref,mix)),ok=True))
        for mode in ['ob','stationary','bw','bw_original','kappa']:
            run('rsdh_'+mode,lambda mode=mode:ob_run(ref,mix,mode))
    return res

def geometries(s,r):
    if s=='HeNe':a=[('He',(0,0,0))];b=[('Ne',(0,0,r))]
    elif s=='HeH2':a=[('He',(r,0,0))];b=[('H',(0,0,-.37)),('H',(0,0,.37))]
    elif s=='He2':a=[('He',(0,0,0))];b=[('He',(0,0,r))]
    elif s=='Ne2':a=[('Ne',(0,0,0))];b=[('Ne',(0,0,r))]
    elif s=='H2dimer':a=[('H',(0,0,-.37)),('H',(0,0,.37))];b=[('H',(r,0,-.37)),('H',(r,0,.37))]
    else:return None
    ghost=lambda x:[('ghost-'+a,b) for a,b in x]
    return {'dimer':a+b,'A':a+ghost(b),'B':ghost(a)+b}
def main():
    p=argparse.ArgumentParser();p.add_argument('system');p.add_argument('r',type=float);p.add_argument('--basis',default='aug-cc-pvtz');p.add_argument('--methods',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=2);p.add_argument('--unrestricted',action='store_true');a=p.parse_args();lib.num_threads(a.threads)
    geom=geometries(a.system,a.r);results={};a.out.mkdir(parents=True,exist_ok=True)
    name=a.out/f'{a.system}_{a.r:g}_{int(a.unrestricted)}.json'
    def save():name.write_text(json.dumps(dict(system=a.system,r=a.r,basis=a.basis,unrestricted=a.unrestricted,parts=results),indent=2))
    if geom:
        for key,atoms in geom.items():
            if key=='B' and a.system in ('He2','Ne2','H2dimer'):
                results[key]=results['A'];save();continue
            print('part',key,flush=True)
            mol=gto.M(atom=atoms,basis=a.basis,verbose=0,max_memory=1600)
            results[key]=evaluate(mol,a.system,a.methods.split(','),False);save()
    else:
        results['dimer']=evaluate(mol_for(a.system,a.r,a.basis),a.system,a.methods.split(','),a.unrestricted);save()
if __name__=='__main__':main()
