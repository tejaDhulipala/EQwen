"""Read-only SMC monitoring plus one Zeus cumulative snapshot per second."""
import csv, math, sys, subprocess
from pathlib import Path
sys.path.insert(0, str(Path('.work/energy-zeus').resolve()))
from zeus_apple_silicon import AppleEnergyMonitor
import ctypes as c, struct, time
io=c.CDLL('/System/Library/Frameworks/IOKit.framework/IOKit')
io.IOServiceMatching.restype=c.c_void_p
s=io.IOServiceGetMatchingService(0,c.c_void_p(io.IOServiceMatching(b'AppleSMC')))
print('SMC present',bool(s))
conn=c.c_uint32()
kr=io.IOServiceOpen(s,c.c_uint32.in_dll(c.CDLL(None),'mach_task_self_'),0,c.byref(conn))
print('SMC access',hex(kr&0xffffffff))
if kr: raise SystemExit(1)
def call(key,op,size=0):
 src=c.create_string_buffer(80)
 dst=c.create_string_buffer(80)
 src[:4]=key.encode()[::-1]
 src[42]=op
 struct.pack_into('<I',src,28,size)
 n=c.c_size_t(80)
 kr=io.IOConnectCallStructMethod(conn,2,src,c.c_size_t(80),dst,c.byref(n))
 if kr or dst.raw[40]: return None
 return dst.raw
keys={}
for key in ('PSTR','PDTR','PD0R','VD0R','ID0R'):
 r=call(key,9)
 if not r: print(key,'unavailable');continue
 n=struct.unpack_from('<I',r,28)[0]
 typ=r[32:36][::-1]
 print(key,n,typ)
 if n==4 and typ==b'flt ': keys[key]=n
def read():
 return {k:round(struct.unpack_from('<f',raw,48)[0],5) for k,n in keys.items() if (raw:=call(k,5,n))}


assert len(keys)==5
out=Path(sys.argv[1])
mode=sys.argv[2]
monitor=AppleEnergyMonitor()
fields=['cpu_total_mj','gpu_mj','dram_mj','ane_mj','performance_cluster_mj','efficiency_cluster_mj','gpu_sram_mj']
clock=time.monotonic_ns
previous=None
def snapshot():
    global previous
    a=clock()
    metrics=monitor.get_cumulative_energy()
    b=clock()
    z=[sum(v) if isinstance(v:=getattr(metrics,k),list) else v for k in fields]
    if any(x is None or not math.isfinite(x) or x<0 for x in z):
        raise RuntimeError(f'Invalid Zeus channels {z}')
    if previous and any(y<x for x,y in zip(previous,z)):
        raise RuntimeError('Counter reset')
    previous=z
    return [a,b,*z]

def load_log(f):
    ps=subprocess.check_output(['/bin/ps','-A','-o','pcpu=,comm=','-r'],text=True)
    rows=[line.split(None,1) for line in ps.splitlines() if line.strip()]
    print(clock(),[(p,Path(name).name) for p,name in rows[:8]],file=f,flush=True)

with open(out/f'{mode}_smc.csv','x',buffering=1) as fs, open(out/f'{mode}_zeus.csv','x',buffering=1) as fz, open(out/f'{mode}_load.txt','x') as fl:
    smc,z=csv.writer(fs),csv.writer(fz)
    smc.writerow(['start_ns','end_ns',*keys])
    z.writerow(['start_ns','end_ns',*fields])
    start=clock()
    for i in range(36000):
        due=start+i*100_000_000
        time.sleep(max(0,(due-clock())/1e9))
        a=clock()
        watts=read()
        b=clock()
        if b-due>500_000_000 or not (0<watts['PDTR']<180) or len(watts)!=5:
            raise RuntimeError(f'Bad SMC sample {watts} or late by {b-due} ns')
        smc.writerow([a,b,*[watts[k] for k in keys]])
        if i%10==0:
            row=snapshot()
            z.writerow(row)
            if i%300==0:
                print(mode,i//10,'s',watts['PDTR'],'W',row[2:],flush=True)
                load_log(fl)
            if mode=='idle' and i==3000:
                break
            if mode!='idle' and (out/'stop').exists():
                break
    print('Capture complete',mode,flush=True)
io.IOServiceClose(conn)
io.IOObjectRelease(s)
