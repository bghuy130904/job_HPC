"""Predeclared reference / benchmark geometries. FCI exact within basis."""
import argparse, json, time, numpy as np
from pathlib import Path
from pyscf import gto,scf,ao2mo,fci,lib,cc
BASIS="cc-pvtz"
K=627.5094740631
GEOMS={'H2':[.74,1.4,2.,3.,5.,8.], 'LiH':[1.6,2.4,3.5,5.,7.], 'H4':[1.6,2.,3.5,6.], 'HeH+':[.8,1.5,3.,6.]}
# H4 rectangular arrangement, each internal H-H length 1.6 A (two stretched H2)
def mol_for(sys,r,basis=BASIS):
    if sys=='H4':
        atoms=[('H',(0,0,-.8)),('H',(0,0,.8)),('H',(r,0,-.8)),('H',(r,0,.8))]
        charge=0
    else:
        a,b,charge={'H2':('H','H',0),'LiH':('Li','H',0),'HeH+':('He','H',1)}[sys]
        atoms=[(a,(0,0,0)),(b,(0,0,r))]
    return gto.M(atom=atoms,basis=basis,charge=charge,spin=0,verbose=0,max_memory=1700)
def hf_for(mol):
    hf=scf.RHF(mol);hf.conv_tol=1e-11;hf.conv_tol_grad=1e-7;hf.max_cycle=150
    hf.kernel();assert hf.converged
    return hf
def main():
    p=argparse.ArgumentParser();p.add_argument('system');p.add_argument('r',type=float);p.add_argument('--basis',default=BASIS);p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=2);a=p.parse_args();lib.num_threads(a.threads)
    start=time.monotonic()
    m=mol_for(a.system,a.r,a.basis);hf=hf_for(m)
    s=fci.FCI(hf,singlet=True);s.conv_tol=2e-10;s.max_cycle=160;s.max_space=16;s.max_memory=1700
    e,vec=s.kernel();ss,mult=s.spin_square(vec,m.nao_nr(),m.nelec)
    rdm=s.make_rdm1(vec,m.nao_nr(),m.nelec); occ=np.linalg.eigvalsh(rdm)[::-1]
    st={'system':a.system,'r':a.r,'basis':a.basis,'nao':m.nao_nr(),'nelec':m.nelectron,'fci':float(e),'converged':bool(s.converged),'s2':float(ss),'natural_occ':occ[:min(10,len(occ))].tolist(),'hf':float(hf.e_tot),'seconds':time.monotonic()-start}
    p=Path(a.out);p.mkdir(exist_ok=True,parents=True);(p/f'{a.system}_{a.r:g}_ref.json').write_text(json.dumps(st,indent=2));print(st,flush=True)
if __name__=='__main__':main()
