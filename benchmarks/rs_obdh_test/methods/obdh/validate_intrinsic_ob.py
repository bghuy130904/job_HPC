import numpy as np
from pyscf import gto,scf,lib
from pycmf.mol import oodh
from bench_intrinsic_ob import IR,IU,solve_amplitudes,rotate,ob_run
from bench_upgrade import eris,make_ref
from intrinsic_reference import mol_for,hf_for
from bench_intrinsic_ob import install_oodh_eri_cache,broken_guess,scf_ok
lib.num_threads(1)
def checks():
    rng=np.random.default_rng(4)
    for un in [False,True]:
        m=mol_for('H2',.74,'cc-pvtz')
        h=scf_ok(scf.UHF(m) if un else scf.RHF(m));e=m.intor('int2e',aosym='s8')
        ref=make_ref(h,.46,.58,h.make_rdm1(),{0.:e})
        obj=(IU if un else IR)(ref);obj.mixed_eri=eris(m,.46,.58)
        eps,c,n=obj._init_orbitals()
        ints=obj.ao2mo().update(c,n);f=[np.diag(x) for x in eps]
        for mode in ['stationary','bw','kappa']:
            b,fp,ec,nit=solve_amplitudes(ints,f,n,mode)
            U=[np.zeros_like(a) for a in f]
            for q,no in zip(U,n):
                for sub in (slice(0,no),slice(no,None)):
                    s=q[sub,sub].shape[0];q[sub,sub]=np.linalg.qr(rng.normal(size=(s,s)))[0]
            c2=[a@q for a,q in zip(c,U)];f2=[q.T@a@q for a,q in zip(f,U)]
            ints.update(c2,n)
            b2,fp2,ec2,nit2=solve_amplitudes(ints,f2,n,mode)
            assert abs(ec2-ec)<1e-9,(mode,ec2-ec)
            for (x,y,t,ss),(_,_,t2,_) in zip(b,b2):
                mats=[U[x][:n[x],:n[x]],U[x][n[x]:,n[x]:],U[y][:n[y],:n[y]],U[y][n[y]:,n[y]:]]
                assert np.max(abs(rotate(t,mats)-t2),initial=0)<1e-8
            print('orbital rotation',un,mode,abs(ec2-ec),flush=True)
            ints.update(c,n)
        b,fp,ec,_=solve_amplitudes(ints,f,n,'bw',alpha=0.)
        from bench_upgrade import mixed_mp2
        assert abs(ec-mixed_mp2(ref,obj.mixed_eri))<1e-9
        print('alpha=0 MP2 endpoint',un,abs(ec-mixed_mp2(ref,obj.mixed_eri)),flush=True)
    # Cached OO-DH integral equivalence.
    m=mol_for('H2',.74,'cc-pvtz');h=hf_for(m);e=m.intor('int2e',aosym='s8')
    from types import SimpleNamespace
    co=h.mo_coeff[:,:1];cv=h.mo_coeff[:,1:];bl=oodh._Blocks(SimpleNamespace(mol=m,with_df=None),[(co,cv),(co,cv)])
    keys=[(0,'ov',1,'ov'),(0,'ov',0,'vv'),(1,'oo',0,'ov'),(0,'vo',1,'vo')]
    orig=[bl.get(*k) for k in keys];install_oodh_eri_cache(m,e)
    for k,a in zip(keys,orig):
        assert np.max(abs(a-bl.get(*k)))<1e-10
    print('OODH cache exact blocks OK',flush=True)
    # Physical additivity at 40 A; no CI whatsoever.
    for mode in ['ob','stationary','bw','bw_original']:
        vals=[]
        for geom in ['He 0 0 0','He 0 0 0; He 0 0 40']:
            m=gto.M(atom=geom,basis='aug-cc-pvtz',verbose=0,max_memory=1600)
            h=hf_for(m);e=m.intor('int2e',aosym='s8');ref=make_ref(h,.46,.58,h.make_rdm1(),{0.:e})
            d=ob_run(ref,eris(m,.46,.58),mode);assert d['ok'];vals.append(d['e'])
        print('additivity 40A',mode,vals[1]-2*vals[0],flush=True)
        assert abs(vals[1]-2*vals[0])<2e-8
if __name__=='__main__':checks()
