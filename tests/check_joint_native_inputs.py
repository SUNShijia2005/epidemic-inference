"""Reject malformed native inputs before handing raw pointers to C++."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from brownian_joint_elbo import compiled
w=np.zeros((2,121));y=np.ones((2,120))
for ww,yy in [(w[:,:120],y),(w,y[:1]),(w,y[:,:119]),(w[:0],y[:0]),(w,-y),(w+np.nan,y),(w,y+np.inf)]:
 try:compiled(ww,yy)
 except ValueError:pass
 else:raise AssertionError('Invalid native input was accepted')
a,b=compiled(w,y);assert a.shape==(2,) and b.shape==(2,121) and np.isfinite(b).all()
print('Native shape/batch/finiteness validation and valid-input behavior: PASS')
