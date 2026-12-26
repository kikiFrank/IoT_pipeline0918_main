import json,sys,re,statistics,csv,collections
import numpy as np
from pathlib import Path
def q(x,p=50):return float(np.percentile(x,p)) if len(x) else None
def avg(x):return float(np.mean(x)) if len(x) else None
def summarize(tag):
 d=json.load(open(tag+'.json'));lines=open(tag+'.log').read().splitlines()
 r=d['series'];t0=d['start'];t1=d['end'];duration=t1-t0
 g=[b['g'][0]*100/b['g'][1] for b in r[1:] if b['g'][1]]
 cpu=np.diff(np.array([x['cpu'] for x in r]),axis=0);cpu=100*(1-cpu[:,3:5].sum(axis=1)/cpu.sum(axis=1))
 out=dict(tag=tag,run=d['D'],duration=duration,cpu=avg(cpu),cpuP95=q(cpu,95),gpu=avg(g),gpuP95=q(g,95),gpuMHz=avg([x['mhz'] for x in r]),peak_ct=max(x['ct'] for x in r),peak_gt=max(x['gt'] for x in r),cma_min=min(x['mem']['CmaFree'] for x in r),available_min=min(x['mem']['MemAvailable'] for x in r),err=d['err_lines'],sigcount=sum(d['sig'].values()))
 for k in ('cnn','sig','watch'):
  out[k+'CPU']=(r[-1][k][0]-r[0][k][0])/duration/d['ticks']
  out[k+'RSS']=avg([x[k][1] for x in r])
  out[k+'Delta']=r[-1][k][1]-r[0][k][1]
 p=[x['paths'] for x in r if x['paths']];out['ready']=min(sum(m[0] for m in x.values()) for x in p);out['readers']=avg([m[2] for x in p for k,m in x.items() if k.endswith('-ai')]);out['continuous']=sum(all(b[k][1]>a[k][1] for a,b in zip(p,p[1:])) for k in p[0])
 assert not d['errors']
 rows=[];gaps=[];fps=[];flow=[];hb=[];watch=collections.defaultdict(list);hbt=collections.defaultdict(list)
 for l in lines:
  if l.startswith('[FLOW] cam-') and len(l.split())==8:
   a=l.split();flow.append([int(a[1][-3:])]+list(map(int,a[2:])))
  if l.startswith('[faceinfer] hb') and 'infer_p50' in l:
   b=dict(re.findall(r'([\w/]+)=([^ ]+)',l));hb.append(b);hbt[int('cam-001:' in l)].append(b)
  if l.startswith('[rtsp-watch] cam-') and 'action=observe' in l:
   b=dict(re.findall(r'([\w/]+)=([^ ]+)',l));watch[(l.split()[1],b['client'])].append(b)
 for k in ['vfps','ifps']:out[k]=sum(avg([float(b[k]) for b in z]) for z in hbt.values())
 for k in ['evict','noslot','err']:out['inc_'+k]=sum(int(z[-1][k])-int(z[0][k]) for z in hbt.values())
 out['queueMean']=avg([int(b['queue']) for b in hb]);out['queueMax']=max(int(b['queue']) for b in hb)
 for i,k in enumerate(['50','95','99']):out['infer'+k]=avg([int(b['infer_p50/95/99'].rstrip('us').split('/')[i])/1000 for b in hb])
 for k in ['appsrc_dropped_frames','skipped','corrupted','pts_jump_count','keyframe_recovery_count']:out[k]=sum(int(z[-1][k])-int(z[0][k]) for z in watch.values())
 out['depth']=max(int(i['appsrc_queue_depth']) for z in watch.values() for i in z)
 age=list(map(int,re.findall('age=(\\d+)ms','\n'.join(lines))))
 for n in (50,95,99,100):out['hbAge'+str(n)]=q(age,n)
 out['ageN']=len(age)
 for c in range(1,13):
  f=np.array([x for x in d['frames'][str(c)] if t0<=x[0]<t1]);dt=np.diff(f[:,0])*1000;gaps+=list(dt);fps.append(len(f)/duration)
  clock=(f[:,0]-f[0,0])*1000-((f[:,1]-f[0,1])%(2**32))/90
  z=np.histogram(f[:,0],bins=t0+np.arange(25)*5)[0]/5
  row=dict(tag=tag,cam='cam-%03d'%c,frames=len(f),fps=fps[-1],min5=min(z),first30=np.mean(z[:6]),last30=np.mean(z[-6:]),gap95=q(dt,95),gap99=q(dt,99),gapMax=max(dt),over200=int(sum(dt>200)),over300=int(sum(dt>300)),over500=int(sum(dt>500)),missSeq=int(f[-1,2]-f[0,2]),drift_ms=q(clock[-90:])-q(clock[:90]))
  if flow:
   a=np.array([v for v in flow if v[0]==c])
   row.update(flowN=len(a),moved=sum(a[:,5]),reject=sum(a[:,6]),cost95=q(a[:,4]/1e3,95),age95=q(a[:,3]/1e3,95),age350=int(sum(a[:,3]>350000)))
  rows.append(row)
 out.update(fps=avg(fps),minfps=min(fps),maxfps=max(fps),min5=min(x['min5'] for x in rows),first30=avg([x['first30'] for x in rows]),last30=avg([x['last30'] for x in rows]),gap95=q(gaps,95),gap99=q(gaps,99),gapMax=max(gaps),drift=q([x['drift_ms'] for x in rows]))
 for k in ('frames','over200','over300','over500','missSeq'):out[k]=sum(x[k] for x in rows)
 if flow:
  a=np.array(flow);n=len(a);out.update(flowN=n,moved=sum(a[:,5]),reject=sum(a[:,6]),over100=sum(a[:,4]>100000),over50=sum(a[:,4]>50000),over20=sum(a[:,4]>20000),age350=sum(a[:,3]>350000),age200=sum(a[:,3]>200000),invalid=sum(a[:,3]<0))
  for k,col in [('flowMs',4),('ageMs',3)]:
   for pct in [50,95,99,100]:out[k+str(pct)]=q(a[:,col]/1e3,pct)
  out['ageFirst']=q(a[:n//4,3]/1000,95);out['ageLast']=q(a[-n//4:,3]/1000,95)
 def norm(dic):return {k:round(float(v),3) if isinstance(v,(float,np.floating)) else int(v) if isinstance(v,np.integer) else v for k,v in dic.items()}
 return norm(out),list(map(norm,rows))
if __name__=='__main__':
 for tag in sys.argv[1:]:
  a,b=summarize(tag);print(a)
  Path(tag+'-summary.json').write_text(json.dumps(dict(metrics=a,channels=b),indent=2))
  with open(tag+'-channels.csv','w',newline='') as fh:
   w=csv.DictWriter(fh,b[0].keys());w.writeheader();w.writerows(b)

