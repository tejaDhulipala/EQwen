"""Offline analysis. No MLX or active sensor access."""
import csv, json, statistics as stats, sys
from pathlib import Path

out=Path(sys.argv[1])
channels=['cpu_total_mj','gpu_mj','dram_mj','ane_mj']

def load(mode,sensor):
    with open(out/f'{mode}_{sensor}.csv') as f:
        rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    for r in rows:
        r['t']=(r['start_ns']+r['end_ns'])/2e9
    gaps=[r['t']-l['t'] for l,r in zip(rows,rows[1:])]
    assert min(gaps)>0 and max(gaps)<(1.5 if sensor=='zeus' else .6)
    if sensor=='zeus':
        assert all(r[k]>=l[k] for l,r in zip(rows,rows[1:]) for k in channels)
    return rows

def dist(v):
    return dict(mean=stats.mean(v),median=stats.median(v),sd=stats.stdev(v),
                p95=stats.quantiles(v,n=100,method='inclusive')[94],min=min(v),max=max(v))

def zeus(z,a,b):
    assert z[0]['t']<=a<b<=z[-1]['t']
    energy={k:0. for k in channels}
    for l,r in zip(z,z[1:]):
        w=max(0,min(r['t'],b)-max(l['t'],a))/(r['t']-l['t'])
        if w:
            for k in channels:
                energy[k]+=w*(r[k]-l[k])/1000
    return energy

def pd(s,a,b,offset=0):
    a+=offset
    b+=offset
    assert s[0]['t']<=a<b<=s[-1]['t']
    return sum(max(0,min(b,r['t'])-max(a,l['t']))*l['PDTR'] for l,r in zip(s,s[1:]))

def cadence(s):
    changes=[r['t'] for l,r in zip(s,s[1:]) if r['PDTR']!=l['PDTR']]
    return dict(raw_polls=len(s),changes=len(changes),
                time_between_changes=dist([b-a for a,b in zip(changes,changes[1:])]),
                range_w=[min(r['PDTR'] for r in s),max(r['PDTR'] for r in s)],
                max_vi_delta_w=max(abs(r['PDTR']-r['VD0R']*r['ID0R']) for r in s))

def write(name,report):
    (out/f'{name}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,indent=2))

s=load('idle','smc')
z=load('idle','zeus')
assert len(z)==301 and len(s)==3001
# A final short hold to the Zeus endpoint, within the last polling tick.
assert 0<=z[-1]['t']-s[-1]['t']<.1
s2=s+[dict(s[-1],t=z[-1]['t'])]
idle_energy=zeus(z,z[0]['t'],z[-1]['t'])
duration=z[-1]['t']-z[0]['t']
idle_pd=pd(s2,z[0]['t'],z[-1]['t'])
idle_w=idle_pd/duration
rows=[]
for l,r in zip(z,z[1:]):
    a,b=l['t'],r['t']
    watts={k.replace('_mj','_w'):(r[k]-l[k])/1000/(b-a) for k in channels}
    rows.append(dict(start_s=a,end_s=b,dt=b-a,pdtr_w=pd(s2,a,b)/(b-a),
                     **watts,zeus_sum_w=sum(watts.values())))
with (out/'idle_1hz.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
if len(sys.argv)==2:
    write('idle_summary',dict(seconds=duration,pdtr_j=idle_pd,pdtr_w=idle_w,
      zeus_j={k[:-3]:v for k,v in idle_energy.items()},
      stats={k:dist([r[k] for r in rows]) for k in rows[0] if k.endswith('_w') or k=='dt'},
      pdtr=cadence(s)))
    raise SystemExit

s=load('models','smc')
z=load('models','zeus')
offsets=[-1,-.5,0,.5,1,1.5,2]
data={}
for arm in ('bf16','q4'):
    trials=[]
    for pos in (1,2):
        r=json.loads((out/f'{arm}-{pos}.json').read_text())
        a,b=r['start_ns']/1e9,r['end_ns']/1e9
        t=b-a
        n=r['sampled_tokens']
        assert n==len(r['sampled_ids']) and not r['partial']
        points={c['phase_tokens']:c['time_ns']/1e9 for c in r['checkpoints'] if c['phase']=='reasoning'}
        lo,hi=points[128],points[640]
        prefix=dict(seconds=hi-lo,pdtr_j_tok=pd(s,lo,hi)/512,
                    zeus_j_tok=sum(zeus(z,lo,hi).values())/512,
                    shifted=[pd(s,lo,hi,d)/512 for d in offsets])
        e=zeus(z,a,b)
        assert all(e[k]>0 for k in channels[:3])
        shifted=[pd(s,a,b,d) for d in offsets]
        energy=pd(s,a,b)
        updates=sum(a<y['t']<=b and x['PDTR']!=y['PDTR'] for x,y in zip(s,s[1:]))
        assert updates>=2 and len(r['kv']['layers'])==28
        trials.append(dict(id=r['id'],seed=r['seed'],tokens=n,seconds=t,tok_s=n/t,reasoning_129_640=prefix,
            kv=r['kv']['type'],kv_bits=r['kv']['bits'],updates=updates,
            pdtr_w=energy/t,pdtr_j=energy,pdtr_j_tok=energy/n,
            shifted_pdtr_j=shifted,zeus_sum_j=sum(e.values()),zeus_j_tok=sum(e.values())/n,
            components_j={k[:-3]:v for k,v in e.items()},idle_adjusted_j_tok=(energy-t*idle_w)/n))
    def total(field):
        return sum(t[field] for t in trials)
    count=total('tokens')
    sec=total('seconds')
    data[arm]=dict(trials=trials,tokens=count,seconds=sec,tok_s=count/sec,
        pdtr_w=total('pdtr_j')/sec,pdtr_j=total('pdtr_j'),pdtr_j_tok=total('pdtr_j')/count,
        idle_adjusted_j_tok=(total('pdtr_j')-sec*idle_w)/count,
        zeus_j_tok=total('zeus_sum_j')/count,
        zeus_adjusted_j_tok=(total('zeus_sum_j')-sec*sum(idle_energy.values())/duration)/count,
        components_w={k[:-3]:sum(t['components_j'][k[:-3]] for t in trials)/sec for k in channels},
        shifted_pdtr_j_tok=[sum(col)/count for col in zip(*(t['shifted_pdtr_j'] for t in trials))])
base,q=data.values()
for l,r in zip(base['trials'],q['trials']):
    assert (l['id'],l['seed'])==(r['id'],r['seed'])
gain={k:1-q[k]/base[k] for k in ['pdtr_j_tok','idle_adjusted_j_tok','zeus_j_tok','zeus_adjusted_j_tok']}
gain['shifted_pdtr']=[1-y/x for x,y in zip(base['shifted_pdtr_j_tok'],q['shifted_pdtr_j_tok'])]
gain['by_question']=[1-y['pdtr_j_tok']/x['pdtr_j_tok'] for x,y in zip(base['trials'],q['trials'])]
write('comparison',dict(**data,offsets_s=offsets,savings=gain,cadence=cadence(s)))
