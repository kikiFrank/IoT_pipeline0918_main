import sys,time,os,re,threading,socket,struct,urllib.request,json,subprocess,statistics as st,hashlib
from pathlib import Path
tag=sys.argv[1];duration=int(sys.argv[2])
P=Path('/opt/aibox/pipeline/output/unified_rtsp')
def cur():return P/json.loads((P/'current.json').read_text())['run']
D=cur()
def status():return json.loads((D/'state.json').read_text())
assert status()['status']=='ready'
pid,pids=[v['pid'] for v in status()['workers']]
assert 'aibox_stream' in Path(f'/proc/{pid}/comm').read_text()
gp=Path('/sys/class/kgsl/kgsl-3d0')
td=[(p,(p/'type').read_text().strip()) for p in Path('/sys/class/thermal').glob('thermal_zone*')]
def read(i):
 url=f'rtsp://127.0.0.1:8554/cam-{i:03}-ai'
 frames=stats[i]=[]
 try:
  with socket.create_connection(('127.0.0.1',8554),timeout=6) as s:
   f=s.makefile('rb',buffering=65536)
   def head():
    lines={}
    while True:
     row=f.readline()
     if not row:raise EOFError()
     if row==b'\r\n':break
     k,v=row.split(b':',1);lines[k.decode().lower()]=v.decode().strip()
    return lines,f.read(int(lines.get('content-length','0')))
   def req(n,verb,base,headers=''):
    s.sendall(f'{verb} {base} RTSP/1.0\r\nCSeq: {n}\r\n{headers}\r\n'.encode())
    if n>3:return
    l=f.readline()
    assert b'200 OK' in l,l
    return head()
   h,b=req(1,'DESCRIBE',url,'Accept: application/sdp\r\n')
   assert b'H264/90000' in b
   base=h['content-base']
   h,_=req(2,'SETUP',base+'trackID=0','Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n')
   ss='Session: '+h['session'].split(';')[0]+'\r\n'
   req(3,'PLAY',base,ss)
   keep=time.monotonic()+23;n=4;seq=None;lost=0
   while not done.is_set():
    h=f.read(4)
    if h==b'RTSP':
     f.readline();head();continue
    if len(h)!=4 or h[0]!=36:raise ValueError(h)
    p=f.read(int.from_bytes(h[2:],'big'))
    if h[1]==0 and len(p)>=12:
     a,pts=struct.unpack_from('>HI',p,2)
     if seq is not None and (a-seq)%65536!=1:lost+=1
     seq=a
     if p[1]&128:frames.append([time.monotonic(),pts,lost])
    if time.monotonic()>keep:
     req(n,'OPTIONS',base,ss);n+=1;keep=time.monotonic()+23
 except Exception as e:errors[i]=str(e)
def paths():
 with urllib.request.urlopen('http://127.0.0.1:9997/v3/paths/list',timeout=2) as r:
  return {it['name']:[it['ready'],it['bytesReceived'],len(it['readers'])] for it in json.load(r)['items'] if re.fullmatch(r'cam-0(?:0[1-9]|1[0-2])(?:-ai)?',it['name'])}
def pro(x):
 path=Path('/proc')/str(x)
 j=(path/'stat').read_text().split()
 return [sum(map(int,j[13:15])),int(j[23])*os.sysconf('SC_PAGE_SIZE')/2**20]
def snap(i):
 t=time.monotonic()
 cpu=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
 mem={k:int(v)/1024 for k,v in re.findall(r'(\w+):\s+(\d+)',Path('/proc/meminfo').read_text()) if k in ('MemAvailable','CmaFree')}
 g=list(map(int,(gp/'gpubusy').read_text().split()))
 temps={k:int((p/'temp').read_text())/1000 for p,k in td if k.startswith(('cpu-','gpuss-'))}
 return dict(t=t,cpu=cpu,cnn=pro(pid),sig=pro(pids),watch=pro(os.getpid()),mem=mem,g=g,mhz=int((gp/'gpuclk').read_text())/1e6,gt=max(v for k,v in temps.items() if k.startswith('gpu')),ct=max(v for k,v in temps.items() if k.startswith('cpu')),paths=paths() if i%5==0 else None)
done=threading.Event();errors={};stats={}
threads=[threading.Thread(target=read,args=(i,),daemon=True) for i in range(1,13)]
for t in threads:t.start()
for _ in range(30):
 time.sleep(.5)
 if sum(len(v)>=12 for v in stats.values())==12:break
print(tag,D.name,pid,'warm',list(map(len,stats.values())),errors,flush=True)
assert all(len(v)>0 for v in stats.values())
files=[(D/f).open(errors='replace') for f in ['cnn.log','siglip2.log']]
for f in files:f.seek(0,2)
start=time.monotonic();series=[]
for i in range(duration+1):
 time.sleep(max(0,start+i-time.monotonic()))
 assert cur()==D
 r=snap(i);series.append(r)
 if i%20==0:
  print(tag,i,'s','min frames',min(len(v) for v in stats.values()),'ready',sum(x[0] for x in r['paths'].values()),r['g'],'cpu temp',r['ct'],errors,flush=True)
done.set()
for t in threads:t.join(.25)
cnn,sig=[f.read() for f in files]
safe=[x for x in cnn.splitlines() if x.startswith(('[rtsp-watch]','[faceinfer] hb','[FLOW]','[PRIVACY_GPU]','[ATLAS_SOURCE]')) or 'graphExecute failed' in x]
Path(tag+'.log').write_text('\n'.join(safe))
sigcounts={c:sig.count('"camera_id":"'+c+'"') for c in ['cam-004','cam-008','cam-011']}
out=dict(ticks=os.sysconf('SC_CLK_TCK'),pid=pid,D=D.name,start=start,end=series[-1]['t'],series=series,frames=stats,errors=errors,sig=sigcounts,err_lines=len(re.findall(r'(?i)\b(error|fatal|assertion|critical|failed)\b',cnn)),cpus=os.cpu_count())
Path(tag+'.json').write_text(json.dumps(out))
print(tag,'done',sigcounts,out['err_lines'],errors,flush=True)
