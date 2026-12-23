"""Experimental fixed-orbital active-pair replacement of RSDH-OB correlation.
Remove all BCH terms involving chosen valence double by evaluating with that
amplitude set to zero, then add exact 2e2o CI correlation of effective mixed
Hamiltonian with the complementary potential frozen at OB determinant density.
No claim of variational/multireference self-consistency.
"""
from bench_upgrade import *
from pyscf import fci
from pycmf.mol import bch
from pycmf.core.amplitudes import Block
parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);parser.add_argument("--threads",type=int,default=2);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);lib.num_threads(args.threads);rows=[]
for r in [.74,1.4,2,3,5,8]:
 mol=gto.M(atom=f'H 0 0 0; H 0 0 {r}',basis='aug-cc-pvtz',verbose=0)
 hf=scf_run(scf.RHF(mol)); e_fci=fci.FCI(hf).kernel()[0]
 for w,l,key in [(.46,.58,'rsdh'),(.46,1.,'full')]:
    ref=make_ref(hf,w,l,hf.make_rdm1(),{});eri=eris(mol,w,l)
    o=R(ref).set(xc=ref.xc,ac=1.,max_cycle=150,conv_tol=1e-10,conv_tol_grad=1e-7);o.mixed_eri=eri;o.kernel()
    en,cs,ns=o._channels();im=o.build(en,cs,ns)
    assert abs(im.e_tot-o.e_tot)<1e-7
    c=cs[0];dm=2*c[:,:1]@c[:,:1].T
    mini=gto.M(atom=mol.atom,basis='sto-3g',verbose=0)
    cross=gto.intor_cross('int1e_ovlp',mini,mol); a=int(np.argmax(np.abs((cross[0]-cross[1])@c[:,1:]))+1)
    masked=[]
    for x,y,t,ss in im.blocks:
        t=t.copy();t[0,a-1,0,a-1]=0
        masked.append(Block(x,y,t,ss))
    v,c0,_=bch.correlation_potential(o.ao2mo(),masked,im.fock_hf,ns,2,weight=2.)
    ec_external=c0+2*np.trace(v[0][:1,:1])
    j,k=scf.hf.dot_eri_dm(eri,dm);h=ref.get_hcore()+ref.get_veff(mol,dm)-j+.5*k
    co=c[:,[0,a]]; h2=co.T@h@co;g2=ao2mo.incore.full(eri,co,compact=False).reshape(2,2,2,2)
    eci=fci.direct_spin1.kernel(h2,g2,2,2,conv_tol=1e-12)[0];edet=2*h2[0,0]+g2[0,0,0,0]
    ecorrected=im.e_ref+ec_external+eci-edet
    rows.append(dict(r=r,method=key,reference=e_fci,ob=o.e_tot,pair_corrected=ecorrected,active_index=a,ob_active_removed=im.e_corr-ec_external,active_ci_corr=eci-edet,converged=bool(o.converged)))
    print(rows[-1],flush=True)
    with open(args.out/'ob_active_control.csv','w') as f:
        q=csv.DictWriter(f,fieldnames=rows[0]);q.writeheader();q.writerows(rows)
