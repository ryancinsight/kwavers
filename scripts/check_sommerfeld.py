"""Independent line images by rotating the integration path to angle pi/4.
Generates the I_0 controls for tests/planar_spectral.rs. Also checks signed
orders against the precomputed, constrained GPOF fit in images.rs.
"""
from pathlib import Path
from ast import literal_eval
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import hankel1

path=Path(__file__).resolve().parents[1]/'crates/kwavers-solver/src/forward/bem/planar/images.rs'
rows=literal_eval('['+path.read_text().split('= &[')[1].split('];')[0]+']')
a,b,c,d=np.array(rows).T
s=np.arange(-8,9)[:,None]
worst=0
for k in [0.2*np.pi,2,10,40*np.pi]:
    for eta in [0.5,2,10]:
        for x,h in [(0.03,0.08),(0.23,0.7),(0,0.1),(0.37,0.08)]:
            def G(t):
                y=h+1j*t
                r=np.sqrt(x*x+y*y)
                return 0.25j*hankel1(abs(s),k*r)*np.where(s>=0,(1j*y-x)/r,(1j*y+x)/r)**abs(s)
            base=G(0)[:,0]
            # Integrating componentwise normalized values avoids losing I0
            # beside much larger high-order terms.
            ray=(1-1j)
            corr,err=quad_vec(lambda t: -2*eta*ray*np.exp(-eta*t*ray)*G(t*ray)[:,0]/base,0,44/eta,
                              epsabs=1e-13,epsrel=1e-13,points=[1/k,4/k,10/k,20/k])
            ref=base*(1+corr)
            if eta==2:
                print(f'({k:.17e},{x:.17e},{h:.17e},{ref[8].real:.17e},{ref[8].imag:.17e}),',flush=True)
            fit=base+G((a+1j*b)/eta)@(c+1j*d)
            worst=max(worst,np.max(abs(fit/ref-1)))
print('max signed-order relative error',worst)
assert worst<1e-9
