"""Create the seven frozen splits, validate each arrival and audit heuristic policies."""
import argparse
import json
import math
from pathlib import Path
import torch
from check_admission import ROOT, load
from datasets_v1 import DIRECTORY, SPLITS, FIELDS, generate, sha, trace_hash, Frozen
from baselines import POLICIES
from audit_kernel import audit


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(t,s,rate):
    counts = t['counts']
    # Exact check against the generator's first draw, not a statistical rejection
    # rule that would resample rare but legitimate Poisson tails.
    expected = torch.poisson(torch.full((1,50),float(rate)),
                             generator=torch.Generator().manual_seed(t['seed'])).long()[0]
    require(torch.equal(counts,expected),'Poisson counts mismatch')
    n = int(counts.sum())
    require(all(t[k].shape == ((n,5) if k=='chain' else (n,)) for k in FIELDS),'Incorrect packing')
    require((t['source']!=t['dest']).all() and
            torch.isin(torch.cat((t['source'],t['dest'])),s['switch_nodes']).all(),'Invalid endpoints')
    for key,low,high in [('holding',1,20),('length',1,5),('sla_class',0,2),
                         ('chain',0,len(s['demands'])-1)]:
        require(((t[key]>=low)&(t[key]<=high)).all(),key)
    for key in ('limit','bandwidth'):
        require((t[key].isfinite() & (t[key]>0)).all(),key)
    lo,hi = s['metadata'].get('bandwidth_range',[0.,10.])
    require(((t['bandwidth']>=lo)&(t['bandwidth']<=hi)).all(),'Bandwidth outside scenario')
    active = torch.arange(1,5)<t['length'][:,None]
    require((~active | (t['chain'][:,1:]!=t['chain'][:,:-1])).all(),'Consecutive duplicate VNF')


def metrics(outcomes, traces):
    records = []
    for t,x in zip(traces,outcomes):
        split = int(t['counts'][:20].sum())
        records.append(dict(seed=t['seed'],requests=len(x),accepted=int(x.sum()),
                            requests_from_20=len(x)-split,accepted_from_20=int(x[split:].sum())))
    result = {}
    for row in [*records,result]:
        for suffix in ('','_from_20'):
            a,n = 'accepted'+suffix,'requests'+suffix
            if row is result:
                row[a] = sum(r[a] for r in records)
                row[n] = sum(r[n] for r in records)
            row['ar'+suffix] = row[a]/row[n] if row[n] else None
    result['episodes'] = records
    return result


def audit_split(s,traces,library,jobs):
    outcomes = audit(s,traces,library,jobs)
    require(all((x[1:]<=x[:1]).all() for x in outcomes),'Accepted infeasible request')
    counts = torch.cat([t['counts'] for t in traces]).double()
    total = torch.zeros(3,dtype=torch.double)
    link = 0.
    for t in traces:
        demand = s['demands'][t['chain']].double()
        valid = torch.arange(5)<t['length'][:,None]
        total += ((demand*valid[...,None]).sum(1)*t['holding'][:,None]).sum(0)
        link += float((t['bandwidth'].double()*t['holding']).sum())
    resources = total/s['capacity'].double().sum(0)/len(counts)
    empty = metrics([x[0] for x in outcomes],traces)
    return dict(requests=int(counts.sum()), slots=len(counts), mean=float(counts.mean()),
                variance=float(counts.var()), nominal_dc_load=resources.tolist(),
                nominal_one_link_load=link/float(s['bandwidth'].double().sum())/len(counts),
                empty_feasible=empty['accepted'],empty_feasible_fraction=empty['ar'],
                baselines={name:metrics([x[i+1] for x in outcomes],traces)
                           for i,name in enumerate(POLICIES)})


def build(directory,library,jobs):
    directory.mkdir(parents=True,exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError('Use an empty directory for a new version. Frozen traces are immutable.')
    manifest = dict(version=1,torch_version=str(torch.__version__),
        train=dict(topology='cogent_dense_hard.pt',rate=50,slots=50,holding_max=20,episodes=200,
                   topology_sha256=sha(ROOT/'env/data/cogent_dense_hard.pt'),
                   seed='30000000 + 100000 * model_seed + i',storage='online'),
        excluded_seeds=[42,43,44,101,102,103,104,105,106],steady_start_slot=20,
        generator_sha256=sha(ROOT/'env/request_gen.py'), kernel_sha256=sha(ROOT/'baseline_kernel.cpp'),
        splits={})
    seen, seeds = set(),set(manifest['excluded_seeds'])
    for name,(topo,rate,size,base) in SPLITS.items():
        path = ROOT/'env/data'/f'{topo}.pt'
        s = load(path)
        meta = dict(version=1,name=name,role='validation' if name.startswith('val_') else 'test',
                    topology=path.name,topology_sha256=sha(path),rate=rate,slots=50,holding_max=20,
                    torch_version=str(torch.__version__),distribution='Poisson',device='cpu')
        traces, hashes = [],[]
        for seed in range(base,base+size):
            t = generate(s,rate,seed)
            validate(t,s,rate)
            digest = trace_hash(t)
            require(seed not in seeds and digest not in seen,'Duplicate trace or seed')
            hashes.append(digest)
            seen.add(digest)
            seeds.add(seed)
            traces.append(t)
        file = directory/f'{name}.pt'
        torch.save(dict(metadata=meta,traces=traces),file)
        # Compute acceptance from serialized inputs, never from a new draw.
        saved = torch.load(file,map_location='cpu',weights_only=True)['traces']
        require([trace_hash(t) for t in saved]==hashes,'Serialization mismatch')
        stats = audit_split(s,saved,library,jobs)
        manifest['splits'][name] = dict(metadata=meta,file=file.name,sha256=sha(file),
            size_bytes=file.stat().st_size,seeds=list(range(base,base+size)),trace_sha256=hashes,**stats)
        print(name,size,stats['requests'],round(stats['empty_feasible_fraction'],5),
              {m:round(v['ar'],5) for m,v in stats['baselines'].items()},flush=True)
    (directory/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf8')


def verify(directory):
    seen, seeds = set(),set()
    for name,(topo,rate,size,start) in SPLITS.items():
        frozen = Frozen(directory/f'{name}.pt')
        require(frozen.seeds==list(range(start,start+size)) and frozen.meta['rate']==rate and
                frozen.topology.stem==topo and frozen.meta['slots']==50 and
                frozen.meta['holding_max']==20,'Invalid split')
        for t in frozen.traces:
            digest = trace_hash(t)
            require(digest not in seen and t['seed'] not in seeds,'Duplicate trace')
            seen.add(digest)
            seeds.add(t['seed'])
        for m in POLICIES:
            ref = frozen.entry['baselines'][m]
            require([r['seed'] for r in ref['episodes']]==frozen.seeds,'Incorrect pairing')
            for suffix in ('','_from_20'):
                n = sum(r['requests'+suffix] for r in ref['episodes'])
                a = sum(r['accepted'+suffix] for r in ref['episodes'])
                require(n==ref['requests'+suffix] and a==ref['accepted'+suffix] and
                        math.isclose(a/n,ref['ar'+suffix]),'Inconsistent baseline')
    print(f'Verified {len(SPLITS)} files, {len(seen)} unique traces')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,default=DIRECTORY)
    p.add_argument('--kernel',type=Path,help='Trusted locally compiled baseline_kernel shared library')
    p.add_argument('--jobs',type=int,default=6)
    p.add_argument('--verify',action='store_true',help='Check existing files without regenerating traffic')
    args=p.parse_args()
    torch.set_num_threads(1)
    if not args.verify:
        if not args.kernel or not args.kernel.is_file():
            p.error('Build baseline_kernel.cpp and pass --kernel, or use --verify')
        build(args.directory,args.kernel,args.jobs)
    verify(args.directory)
