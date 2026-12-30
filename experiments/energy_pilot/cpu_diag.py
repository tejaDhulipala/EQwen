"""Unscored diagnostic: where does CPU energy go? 1,024 tokens, one arm."""
import sys,time,subprocess,os,resource
sys.path[:0]=['experiments/energy_pilot','.work/energy-zeus']
from infer import Pilot,PilotSteps
from zeus_apple_silicon import AppleEnergyMonitor
arm=sys.argv[1]; m=Pilot(arm); mx=m._mx; mon=AppleEnergyMonitor()
def gen(n):
    build=wait=0
    with mx.stream(m._stream):
        mx.random.seed(1); s=PilotSteps(m); cur=s.draw(s.prefill(m.prompt('What is 1 + 1?')[2])); s.queue(cur)
        for _ in range(n-1):
            a=time.monotonic_ns(); nx=s.draw(s.feed(cur)); b=time.monotonic_ns(); s.queue(nx); c=time.monotonic_ns(); s.read(cur); d=time.monotonic_ns()
            build+=b-a; wait+=d-c; q[0]+=c-b; cur=nx
        s.sync(cur)
    return build,wait
q=[0]; gen(200); time.sleep(3); q=[0]
prof=subprocess.Popen(['/usr/bin/sample',str(os.getpid()),'3','-file',f'.work/sample-{arm}.txt'],stdout=-3,stderr=-3) if len(sys.argv)>2 else None
a=mon.get_cumulative_energy(); p=time.process_time(); th=resource.getrusage(resource.RUSAGE_SELF); t=time.monotonic()
b,w=gen(1024)
dt=time.monotonic()-t; cpu=time.process_time()-p; z=mon.get_cumulative_energy(); th2=resource.getrusage(resource.RUSAGE_SELF)
g=lambda k:(sum(getattr(z,k)) if isinstance(getattr(z,k),list) else getattr(z,k))-(sum(getattr(a,k)) if isinstance(getattr(a,k),list) else getattr(a,k))
print(arm,'profiled' if prof else '',f'{dt:.2f}s {1024/dt:.0f}tok/s cpu_time {cpu:.2f}s = {100*cpu/dt:.0f}% core, {1e3*cpu/1024:.2f} ms/tok (sys {th2.ru_stime-th.ru_stime:.2f}s)')
print(f'  per token ms: python graph build {b/1024e6:.2f}, submit {q[0]/1024e6:.2f}, wait {w/1024e6:.2f}')
print('  W:',{k:round(g(k)/1e3/dt,3) for k in ('cpu_total_mj','performance_cluster_mj','efficiency_cluster_mj','gpu_mj','dram_mj')},flush=True)
if prof: prof.wait()
