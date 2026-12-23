"""Full-Coulomb OBMP2+W/OBLCCD controls from pycmf. No extension to OBDH."""
import argparse,json,time
from pathlib import Path
from pyscf import lib
from pycmf.mol.obmp2 import OBMP2W, OBLCCD
from intrinsic_reference import mol_for,hf_for
from bench_intrinsic_ob import value
p=argparse.ArgumentParser();p.add_argument('system');p.add_argument('r',type=float);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
lib.num_threads(1)
m=mol_for(a.system,a.r,'cc-pvtz');h=hf_for(m);h._eri=m.intor('int2e',aosym='s8')
d={}
for name,fn in [('obmp2w',OBMP2W),('oblccd',OBLCCD)]:
    t=time.monotonic()
    try:
        o=fn(h,max_cycle=80,conv_tol=1e-10,conv_tol_grad=1e-7,verbose=4);o.kernel();d[name]=value(o)
    except Exception as e:d[name]={'ok':False,'error':repr(e)}
    d[name]['seconds']=time.monotonic()-t
    print(name,d[name],flush=True)
a.out.mkdir(exist_ok=True);(a.out/f'{a.system}_{a.r:g}.json').write_text(json.dumps(d,indent=2))
