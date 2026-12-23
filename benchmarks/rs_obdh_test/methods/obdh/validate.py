import numpy as np
from pyscf import gto,scf,lib
from bench_upgrade import *
lib.num_threads(2)
# independent cross-check full, LR and mixed MP2 using same canonical orbitals,
# and finite difference of the energy functional against its AO Fock.
for u in [False,True]:
 mol=gto.M(atom='H 0 0 0; H 0 0 0.74',basis='aug-cc-pvtz',verbose=0)
 hf=scf_run((scf.UHF if u else scf.RHF)(mol))
 cache={}
 w,l=.46,.58
 ref=make_ref(hf,w,l,hf.make_rdm1(),cache)
 d=ref.make_rdm1()
 # fixed symmetric, trace-preserving tangent direction
 c=ref.mo_coeff[0] if u else ref.mo_coeff
 delta=np.outer(c[:,0],c[:,1])+np.outer(c[:,1],c[:,0])
 if u:delta=np.stack([delta,delta*.4])
 delta=0.1*delta+0.05*d
 f=ref.get_hcore()+ref.get_veff(mol,d)
 h=1e-5
 ep=ref.energy_tot(dm=d+h*delta);em=ref.energy_tot(dm=d-h*delta)
 ana=np.sum(f*delta);num=(ep-em)/(2*h)
 print('u',u,'Fock derivative analytic/numeric',ana,num,'diff',ana-num)
 assert abs(ana-num)<1e-7
 full=eris(mol,w,1.);lr=eris(mol,w,0.);sr=full-lr
 e_lr=mixed_mp2(ref,lr);e_sr=mixed_mp2(ref,sr)
 e_cross=mixed_mp2(ref,full)-e_lr-e_sr
 e_mix=mixed_mp2(ref,eris(mol,w,l))
 print('LR SR cross weighted total',e_lr,e_sr,l*e_cross,l*l*e_sr,e_mix,'identity residual',e_mix-(e_lr+l*e_cross+l*l*e_sr))
 assert abs(e_mix-(e_lr+l*e_cross+l*l*e_sr))<1e-10
 assert abs(mixed_mp2(hf,full)-float(mp.MP2(hf).kernel(with_t2=False)[0]))<1e-8
