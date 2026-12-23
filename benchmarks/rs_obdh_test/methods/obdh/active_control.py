"""Restricted H2: replace double excitation of valence pair by exact CI.
Fixed reference-density SR functional; experimental diagnosis, not a
self-consistent multiconfigurational srDFT or production OBDH.
"""
from bench_upgrade import *
from pyscf import fci
parser=argparse.ArgumentParser();parser.add_argument("--out",type=Path,required=True);parser.add_argument("--threads",type=int,default=2);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);lib.num_threads(args.threads)
rows=[]
for r in [.74,1.4,2,3,5,8]:
 mol=gto.M(atom=f'H 0 0 0; H 0 0 {r}',basis='aug-cc-pvtz',verbose=0)
 hf=scf_run(scf.RHF(mol)); cache={}
 e_fci=fci.FCI(hf).kernel()[0]
 for w,l,key in [(.5,0.,'rsh'),(.46,.58,'rsdh'),(.46,1.,'full')]:
    ref=make_ref(hf,w,l,hf.make_rdm1(),cache); eri=eris(mol,w,l)
    d=ref.make_rdm1(); j,k=scf.hf.dot_eri_dm(eri,d)
    h=ref.get_hcore()+ref.get_veff(mol,d)-j+.5*k
    c=ref.mo_coeff; ep=ref.mo_energy
    # Select canonical virtual with largest overlap with antisymmetric
    # minimal 1s pair (not necessarily LUMO in a diffuse large basis).
    mini=gto.M(atom=mol.atom,basis='sto-3g',verbose=0)
    cross=gto.intor_cross('int1e_ovlp',mini,mol)
    overlap=(cross[0]-cross[1])@c
    a=int(np.argmax(np.abs(overlap[1:]))+1)
    co=c[:,[0,a]];h2=co.T@h@co;g2=ao2mo.incore.full(eri,co,compact=False).reshape(2,2,2,2)
    edet=2*h2[0,0]+g2[0,0,0,0]
    eci=fci.direct_spin1.kernel(h2,g2,2,2,conv_tol=1e-12)[0]
    active_mp2=g2[0,1,0,1]**2/(2*(ep[0]-ep[a]))
    emp2=mixed_mp2(ref,eri)
    epair=ref.e_tot+emp2-active_mp2+eci-edet
    # Exact full two-electron CI of the frozen complementary-potential Hamiltonian.
    hm=c.T@h@c;gm=ao2mo.incore.full(eri,c,compact=True)
    edet_full=2*hm[0,0]+g2[0,0,0,0]
    efull=fci.direct_spin1.kernel(hm,gm,c.shape[1],2,conv_tol=1e-10)[0]
    emixed=ref.e_tot+efull-edet_full
    rows.append(dict(r=r,method=key,reference=e_fci,mp2=ref.e_tot+emp2,pair_corrected=epair,full_mixed_ci=emixed,active_index=a,active_mp2=active_mp2,active_ci_corr=eci-edet,delta=ep[a]-ep[0]))
    print(rows[-1],flush=True)
with open(args.out/'active_control.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
