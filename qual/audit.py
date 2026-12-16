import numpy as np, json
from pathlib import Path
def audit(rate,path):
 data=np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf8')
 findings={}
 for case in ('venturi','fork'):
  x=data[data['case']==case]
  raw=np.loadtxt(case+'.csv',delimiter=',',skiprows=1)
  raw=raw[raw[:,2]==1]
  assert np.array_equal(x['i'],raw[:,0]) and np.array_equal(x['j'],raw[:,1])
  v=raw[:,3 if case=='venturi' else 4]
  assert np.array_equal(x['physical'],v)
  period=rate*1540/(2*5e6)
  N=128; dv=period/N
  f=np.remainder(v+period/2,period)-period/2
  z=np.exp(2j*np.pi*v[:,None]/period*np.arange(N))
  z-=z.mean(axis=1,keepdims=True)
  lag=np.angle((z[:,1:]*z[:,:-1].conj()).sum(axis=1))*period/(2*np.pi)
  powr=abs(np.fft.fft(z*np.hanning(N)))**2
  peak=np.fft.fftfreq(N)[powr.argmax(axis=1)]*period
  peak[powr.max(axis=1)<=1e-20]=np.nan
  assert np.allclose(x['kasai'],f,atol=1e-10,rtol=0)
  assert np.allclose(x['colour'],lag,atol=1e-10,rtol=0)
  assert np.allclose(x['pw'],peak,atol=1e-10,rtol=0,equal_nan=True)
  circular=np.abs(np.remainder(x['pw']-f+period/2,period)-period/2)
  good=(abs(f)>dv)&(abs(f)<period/2-dv)
  assert np.all(x['pw'][good]*f[good]>0)
  assert np.nanmax(circular)<=dv
  findings[case]=dict(fluid=len(v),min_ms=v.min(),max_ms=v.max(),wrapped=int(sum(abs(v)>=period/2)),kasai_max_error=max(abs(x['kasai']-f)),colour_max_error=max(abs(x['colour']-f)),colour_opposite=int(sum(x['colour']*f<0)),PW_empty=int(sum(np.isnan(peak))),PW_sign_difference=int(sum(x['pw']*f<0)),PW_more_than_half_bin=int(sum(circular>dv/2)),PW_max_circular_error=np.nanmax(circular),PW_resolved=int(sum(good)),PW_resolved_sign_errors=int(sum(x['pw'][good]*f[good]<0)))
 return findings
results={str(rate):audit(rate,file) for rate,file in [(5000,'estimates.csv'),(6000,'higher.csv')]}
print(json.dumps(results,indent=2))
