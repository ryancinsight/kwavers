"""Independent 24-state dense model, compared to the Rust trace for every frame."""
import io, subprocess, sys
import numpy as np
import scipy
from scipy.linalg import solve
rng = np.random.default_rng(2329)
n = 4
states = 6*n
i3 = np.eye(3)
h = np.kron(np.eye(n),np.hstack((i3, np.zeros((3,3)))))
times = np.cumsum(rng.choice([1e-4, .01, .03125, .12, .5],size=2048))
sigma = rng.choice([1e-6, 1e-4, .01, .35],size=times.size)
z = np.sin(times[:,None] * np.arange(1,13)[None,:]*.07) + sigma[:,None]*rng.normal(size=(len(times),3*n))
inputs=io.StringIO()
np.savetxt(inputs,np.column_stack((times,sigma,z)),fmt="%.17g")
out=subprocess.run([sys.argv[1],"trace"],input=inputs.getvalue(),text=True,capture_output=True)
if out.returncode: raise RuntimeError(out.stderr)
actual=np.loadtxt(io.StringIO(out.stdout))
assert actual.shape==(len(times),28)
p=np.eye(states)
mean=np.zeros(states)
last=0.
maxerr=np.zeros(4)
minimum=np.inf
index=np.arange(states).reshape(n,2,3).transpose(0,2,1).flatten()
for k,(t,sd,measurement) in enumerate(zip(times,sigma,z)):
    dt=t-last
    f=np.eye(states)+np.diag(np.tile([dt]*3+[0.]*3,n)[:-3],3)
    g=np.kron(np.eye(n),np.vstack((dt**2*.5*i3,dt*i3)))
    r=sd**2*np.eye(3*n)
    pred=f@p@f.T + .01*g@g.T
    mean=f@mean
    gain=solve(h@pred@h.T+r,h@pred,assume_a="pos").T
    mean+=gain@(measurement-h@mean)
    a=np.eye(states)-gain@h
    p=a@pred@a.T+gain@r@gain.T
    block=actual[k,-4:].reshape(2,2)
    assert np.array_equal(block,block.T)
    minimum=min(minimum, np.linalg.eigvalsh(block)[0])
    grouped=p[np.ix_(index,index)]
    expected=np.kron(np.eye(3*n),block)
    off=grouped.copy()
    for j in range(3*n): off[2*j:2*j+2,2*j:2*j+2]=0
    delta=abs(actual[k,:states]-mean).reshape(n,6)
    maxerr=np.maximum(maxerr,[delta[:,:3].max(),delta[:,3:].max(),abs(grouped-expected).max(),abs(off).max()])
    np.testing.assert_allclose(actual[k,:states],mean,rtol=2e-10,atol=1e-10)
    np.testing.assert_allclose(expected,grouped,rtol=1e-10,atol=1e-14)
    last=t
assert minimum >= 0 and maxerr[-1]==0
# Counterexample: shared observation noise breaks the independence premise.
r=np.eye(12); r[0,3]=r[3,0]=.25
gain=solve(h@h.T+r,h,assume_a="pos").T
assert abs(gain[0,3])>0.06
print("NumPy",np.__version__,"SciPy",scipy.__version__,"seed 2329")
print(len(times),"frames, four elements, 24 states, 12 measurements")
print("max abs position, velocity, covariance, off-block",*maxerr)
print("min eigenvalue", minimum, "coupled control gain",gain[0,3])
print("PASS")
if len(sys.argv) > 2:
    inputs = io.StringIO()
    np.savetxt(inputs, np.column_stack((times,np.full(len(times),1e-4),z)), fmt="%.17g")
    def constant_sigma(binary):
        result = subprocess.run([binary,"trace"],input=inputs.getvalue(),text=True,capture_output=True,check=True)
        return np.loadtxt(io.StringIO(result.stdout))
    new=constant_sigma(sys.argv[1])[:,:24].reshape(-1,4,6)[:,:,:3].reshape(-1,12)
    old=constant_sigma(sys.argv[2])
    print("constant sigma vs dense control max abs position", np.max(abs(old-new)))
    np.testing.assert_allclose(new,old,rtol=1e-9,atol=1e-10)
    print("constant noise parity PASS")
