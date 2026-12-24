"""Train or evaluate HRL-GATv2 v8. Run python train.py --help."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch

from check_admission import ROOT, load, generate_traffic, GPUEnvironment
from collector import Collector
from features import Features
from learner import Learner
from h1_metrics import H1Metrics, paired
from replay import Replay
from datasets_v1 import bind_split, train_seed
from baselines import POLICIES, run as baseline_run


def traffic(s, seeds, slots, rate):
    # Same CPU traces for both devices, all batch widths and all policies.
    device = s['capacity'].device
    cpu = {k: s[k].cpu() for k in ('capacity','switch_nodes','demands','hops','typical_time')}
    cpu['metadata'] = s['metadata']
    data = [generate_traffic(cpu,1,slots,rate,i) for i in seeds]
    width = max(d['valid'].size(2) for d in data)
    out = {}
    for k in data[0]:
        x = data[0][k]
        if x.ndim == 2:
            out[k] = torch.cat([d[k] for d in data]).to(device)
        else:
            y = x.new_zeros(len(data),slots,width,*x.shape[3:])
            for j,d in enumerate(data):
                y[j,:,:d[k].size(2)] = d[k][0]
            out[k] = y.to(device)
    return out


def summary(e):
    result = []
    for i in range(e.B):
        n, a = int(e.resolved[i]), int(e.accepted[i])
        ns = int(e.traffic['counts'][i,20:].sum())
        ac = int(e.reward_bank[i,20:].sum())
        result.append(dict(requests_from_20=ns,accepted_from_20=ac,ar_from_20=ac/ns if ns else None,
                           requests=n, accepted=a, aborted=n-a, ar=a/n if n else None,
                           cost=float(e.cost[i]), delay=float(e.accepted_delay[i])))
    return result


def aggregate(records):
    n = sum(r['requests'] for r in records)
    a = sum(r['accepted'] for r in records)
    rates = [r['ar'] for r in records if r['ar'] is not None]
    cost = sum(r['cost'] for r in records)
    ns = sum(r['requests_from_20'] for r in records)
    ac = sum(r['accepted_from_20'] for r in records)
    return dict(requests_from_20=ns,accepted_from_20=ac,ar_from_20=ac/ns if ns else None,
                requests=n, accepted=a, aborted=n-a, ar=a/n if n else None,
                std=float(np.std(rates,ddof=1)) if len(rates)>1 else None,
                cost_per_request=cost/n if n else None, cost_per_accepted=cost/a if a else None,
                delay_per_accepted=sum(r['delay'] for r in records)/a if a else None)


def environment(f, seeds, cfg, dataset=None):
    t = dataset.batch(seeds,f.device) if dataset else traffic(f.s,seeds,cfg.slots,cfg.rate)
    env = GPUEnvironment(f.s,t,cfg.rate,debug=cfg.debug,optional_abort=True)
    env.traffic_seeds = list(seeds)
    return env


@torch.no_grad()
def evaluate(agent, f, seeds, cfg, order='learned', dataset=None):
    mode = agent.training
    agent.eval()
    start = time.perf_counter()
    records = []
    logs = Counter()
    monitor = H1Metrics(agent.high) if order=='learned' and getattr(getattr(agent,'high',None),'version',7)==8 else None
    for i in range(0,len(seeds),cfg.eval_envs):
        group = seeds[i:i+cfg.eval_envs]
        e = environment(f,group,cfg,dataset)
        collector = Collector(f,e,agent,eval_order=order,monitor=monitor)
        collector.run()
        logs.update(collector.logs)
        records.extend(dict(seed=k,**record) for k,record in zip(group,summary(e)))
    agent.train(mode)
    if monitor is not None:
        diagnostics = monitor.result()
        dropped = sum(v for k,v in logs.items() if k.startswith('dropped_slot_'))
        total = sum(r['requests'] for r in records)
        diagnostics['stop_dropped_ratio'] = dropped/total if total else None
    else:
        diagnostics = {}
    return dict(h1=diagnostics,**aggregate(records),episodes=records,dataset_sha256=dataset.digest if dataset else None,events=dict(logs),order=order,
                seconds=time.perf_counter()-start)


def validation_baselines(cfg, seeds):
    """One CPU reference pass over exactly the traces used for validation."""
    path = Path(cfg.topology)
    if not path.is_file():
        path = ROOT/'env/data'/path.with_suffix('.pt').name
    threads = torch.get_num_threads()
    try:
        env, _, _ = baseline_run(seeds, cfg.slots, cfg.rate, topology=path)
    finally:
        torch.set_num_threads(threads)
    records = summary(env)
    n = len(seeds)
    result = {}
    for i, name in enumerate(POLICIES):
        group = records[i*n:(i+1)*n]
        result[name] = dict(**aggregate(group), episodes=[
            dict(seed=seed, **episode) for seed, episode in zip(seeds,group)])
    return result


def validation_record(metrics, references, completed):
    counts = [(e['seed'], e['requests']) for e in metrics['episodes']]
    for name, ref in references.items():
        if counts != [(e['seed'],e['requests']) for e in ref['episodes']]:
            raise ValueError(f'Validation traffic mismatch for {name}')
    delta = {name: None if metrics['ar'] is None else 100*(metrics['ar']-ref['ar'])
             for name,ref in references.items()}
    phase = {'small-first':'validation_l1','small-first-stop':'validation_l1_stop',
             'learned':'validation'}[metrics['order']]
    steady = {key:None if metrics['ar_from_20'] is None else
              100*(metrics['ar_from_20']-ref['ar_from_20']) for key,ref in references.items()}
    return dict(phase=phase,completed=completed,delta_pp=delta,delta_from_20_pp=steady,**metrics)


def check_warmup(metrics, control):
    """V3 starts as V2. Near-equal scores may flip in float32 and shift a few later requests."""
    n = metrics['h1'].get('decisions',0)
    mismatches = round((1-metrics['h1'].get('rule_match_rate',1.))*n)
    gap = 0. if metrics['ar'] is None else 100*abs(metrics['ar']-control['ar'])
    if mismatches > max(1,n//1000):
        raise RuntimeError(f'Warm-up V3 differs from Small-first + STOP on {mismatches}/{n} decisions')
    if gap > .1:
        print(f'WARNING: warm-up V3 and V2 differ by {gap:.3f} pp AR',flush=True)


def save(data, path, stream=False):
    temp = path.with_suffix('.tmp')
    # The zip format pickles everything into RAM first: about 8 GB extra for a full
    # replay. The older format writes straight to disk and torch.load reads both.
    options = dict(_use_new_zipfile_serialization=False,pickle_protocol=4) if stream else {}
    torch.save(data,temp,**options)
    temp.replace(path)


def checkpoint(learner, cfg, meta, completed, steps, best, epsilon):
    return dict(version=8, config=dict(vars(cfg),prior_alpha=learner.model.high.alpha,
                prior_threshold=learner.model.high.threshold,prior_clip=learner.model.high.clip,
                residual_bound=learner.model.high.bound), topology=meta, completed=completed, steps=steps,
                best=best, epsilon=epsilon, updates=learner.updates, joint=learner.joint,
                online=learner.model.state_dict(),target=learner.target.state_dict(),
                optimizer=learner.optimizer.state_dict(),python_rng=random.getstate(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if learner.f.device.type=='cuda' else [])


def restore(learner, state):
    learner.model.load_state_dict(state['online'])
    learner.target.load_state_dict(state['target'])
    learner.optimizer.load_state_dict(state['optimizer'])
    learner.updates = state['updates']
    learner.joint = state['joint']
    random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])


def log(out, record):
    line = json.dumps(record,allow_nan=False)
    with (out/'metrics.jsonl').open('a',encoding='utf8') as stream:
        stream.write(line+'\n')
    print(line,flush=True)


def train(cfg, f, meta, dataset=None):
    out = Path(cfg.out)
    out.mkdir(exist_ok=True,parents=True)
    if not cfg.resume and any((out/name).exists() for name in ('last.pt','best.pt','metrics.jsonl')):
        raise FileExistsError('Choose an unused --out directory or use --resume.')
    learner = Learner(f,cfg.gamma,prior_alpha=cfg.prior_alpha,prior_threshold=cfg.prior_threshold,
                      prior_clip=cfg.prior_clip,residual_bound=cfg.residual_bound,residual_l2=cfg.residual_l2)
    replay = Replay(cfg.high_capacity,cfg.low_capacity)
    completed,steps,best = 0,0,-1.
    references = None
    if cfg.resume:
        # Full resume contains pickled replay objects. Only use a locally created, trusted file.
        state = torch.load(cfg.resume,map_location='cpu',weights_only=False)
        if state['version'] != 8 or state['topology'] != meta or 'replay' not in state:
            raise ValueError('Expected matching v8 full checkpoint with replay')
        for k in vars(cfg).keys()-{'out','resume','full','debug','threads','evaluate','eval_order','eval_envs'}:
            if state['config'][k] != getattr(cfg,k):
                raise ValueError(f'Incompatible resume option: {k}')
        restore(learner,state)
        replay = state.pop('replay')
        completed,steps,best = state['completed'],state['steps'],state['best']
        references = state.get('validation_baselines')
        del state
    log(out,dict(config=vars(cfg),topology=meta))
    val_seeds = dataset.seeds if dataset else list(range(10000000,10000000+cfg.validation))
    if dataset:
        references = dataset.entry['baselines']
    if references is None:
        print(f'Running six validation baselines on {len(val_seeds)} traces...',flush=True)
        references = validation_baselines(cfg,val_seeds)
        log(out,dict(phase='validation_baselines',seeds=val_seeds,baselines=references))
    elif not (out/'validation_baselines.json').exists():
        log(out,dict(phase='validation_baselines',seeds=val_seeds,baselines=references,cached=True))
    (out/'validation_baselines.json').write_text(json.dumps(references,indent=2,allow_nan=False),
                                                 encoding='utf8')
    while completed < cfg.episodes:
        warm = completed < cfg.warmup
        if not warm:
            learner.start_joint()
        limit = cfg.warmup if warm else min(cfg.episodes,(completed//cfg.validate_every+1)*cfg.validate_every)
        size = min(cfg.envs,limit-completed)
        # Disjoint from exploratory, validation and test seeds. Pair the two
        # discounts by using identical arrivals for the same initialization seed.
        seeds = [train_seed(cfg.seed,i) for i in range(completed,completed+size)]
        e = environment(f,seeds,cfg)
        progress = max(0,completed-cfg.warmup)/max(1,(cfg.episodes-cfg.warmup)*.6)
        epsilon = None if warm else max(.05,.30-.25*progress)
        threshold = meta['file']=='cogent_dense_hard.pt' and cfg.slots==50 and cfg.rate==50
        collector = Collector(f,e,learner.model,replay,warm,epsilon,threshold,learner.updates)
        start = time.perf_counter()
        before = learner.updates
        if f.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        with (out/'updates.jsonl').open('a',encoding='utf8') as stream:
            def after_step(current):
                nonlocal steps
                steps += 1
                enough = len(replay.low) >= cfg.min_replay and (warm or len(replay.high)>=cfg.min_replay)
                if steps % cfg.update_every == 0 and enough:
                    stats = learner.update(replay,cfg.batch)
                    current.version = learner.updates
                    stream.write(json.dumps(dict(update=learner.updates,step=steps,**stats),allow_nan=False)+'\n')
                if steps % cfg.report_every == 0:
                    print(f'step={steps} episodes={completed} updates={learner.updates} '
                          f'accepted={int(e.accepted.sum())}/{int(e.resolved.sum())}',flush=True)
            collector.run(after_step)
        completed += size
        peak = torch.cuda.max_memory_allocated() if f.device.type=='cuda' else 0
        log(out,dict(phase='warm' if warm else 'joint',completed=completed,seeds=seeds,
                     steps=steps,updates=learner.updates,updates_batch=learner.updates-before,
                     epsilon=epsilon,seconds=time.perf_counter()-start,peak_bytes=peak,
                     buffers=[len(replay.high),len(replay.low)],events=dict(collector.logs),
                     **aggregate(summary(e))))
        improved = False
        validate_joint = not warm and (completed%cfg.validate_every==0 or completed==cfg.episodes)
        if (warm and completed==cfg.warmup) or validate_joint:
            fixed = evaluate(learner.model,f,val_seeds,cfg,order='small-first',dataset=dataset)
            log(out,validation_record(fixed,references,completed))
            control = evaluate(learner.model,f,val_seeds,cfg,order='small-first-stop',dataset=dataset)
            log(out,validation_record(control,references,completed))
            metrics = evaluate(learner.model,f,val_seeds,cfg,dataset=dataset)
            record = validation_record(metrics,references,completed)
            record['joint_minus_l1_pp'] = (None if metrics['ar'] is None else
                                            100*(metrics['ar']-fixed['ar']))
            record['v3_minus_v2'] = paired(metrics,control)
            record['joint_minus_l1_stop_pp'] = record['v3_minus_v2']['ar']['pooled_pp']
            log(out,record)
            improved = metrics['ar'] is not None and metrics['ar']>best
            if improved:
                best = metrics['ar']
        state = checkpoint(learner,cfg,meta,completed,steps,best,epsilon)
        state['validation_baselines'] = references
        save(state,out/'last.pt')
        if warm and completed==cfg.warmup:
            save(state,out/'warmup.pt')
        if improved:
            save(state,out/'best.pt')
        if cfg.full:
            save(dict(state,replay=replay),out/'resume.pt',stream=True)
        # Checkpoints are written first, so a failed check never discards the warm-up.
        if warm and completed==cfg.warmup:
            check_warmup(metrics,control)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--topology')
    p.add_argument('--dataset',help='Defaults to validation. Specify a test file explicitly for final evaluation.')
    p.add_argument('--eval-envs',type=int,default=16,help='Parallel validation/evaluation traces (default 16)')
    p.add_argument('--slots',type=int)
    p.add_argument('--validation',type=int)
    p.add_argument('--out',default='runs/v8')
    p.add_argument('--prior-alpha',type=float,default=.1)
    p.add_argument('--prior-threshold',type=float,default=.20)
    p.add_argument('--prior-clip',type=float,default=.60)
    p.add_argument('--residual-bound',type=float,default=.002)
    p.add_argument('--residual-l2',type=float,default=1.,help='L2 weight on raw H1 advantages, prevents tanh saturation')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    for key,default in dict(seed=1,episodes=200,warmup=8,envs=8,batch=64,
                             high_capacity=50000,low_capacity=200000,min_replay=1000,update_every=4,
                             validate_every=24,threads=1,report_every=250).items():
        p.add_argument('--'+key.replace('_','-'),type=int,default=default)
    p.add_argument('--rate',type=float)
    p.add_argument('--gamma',type=float,choices=(1.,.95),default=1.)
    p.add_argument('--debug',action='store_true')
    p.add_argument('--full',action='store_true',help='Also save CPU replay for exact batch-boundary resume')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--evaluate',metavar='CHECKPOINT')
    mode.add_argument('--resume',metavar='TRUSTED_LOCAL_RESUME_PT')
    p.add_argument('--test-seeds',nargs='+',type=int)
    p.add_argument('--eval-order',choices=['learned','small-first','small-first-stop'],default='learned',
                   help='With --evaluate: H1, Small-first, or Small-first with threshold STOP, all with greedy L1')
    cfg = p.parse_args()
    if cfg.test_seeds and not cfg.evaluate:
        p.error('--test-seeds requires --evaluate')
    if cfg.episodes>100000:
        p.error('At most 100000 episodes per model seed')
    frozen = bind_split(cfg,p,training=not cfg.evaluate)
    if not cfg.evaluate and cfg.eval_order != 'learned':
        p.error('--eval-order is for --evaluate; training automatically validates all three orders')
    if min(cfg.threads,cfg.episodes,cfg.slots,cfg.batch,cfg.envs,cfg.update_every,cfg.validation,
           cfg.report_every,cfg.validate_every,cfg.eval_envs) < 1 or cfg.rate<=0:
        p.error('Positive sizes and arrival rate required')
    if cfg.residual_l2<0:
        p.error('--residual-l2 must be nonnegative')
    if cfg.warmup<0 or cfg.warmup>=cfg.episodes or cfg.seed<0:
        p.error('Require 0 <= warmup < episodes and a nonnegative seed')
    if not cfg.batch<=cfg.min_replay<=min(cfg.high_capacity,cfg.low_capacity):
        p.error('Require batch <= min-replay <= each capacity')
    return cfg,frozen


def main():
    cfg,dataset = parse()
    torch.set_num_threads(cfg.threads)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    path = Path(cfg.topology)
    if not path.is_file():
        path = ROOT/'env/data'/path.with_suffix('.pt').name
    s = load(path,cfg.device)
    f = Features(s)
    meta = dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bandwidth=s['metadata'].get('bandwidth_range',[0.,10.]),seed=s['metadata'].get('seed',0))
    if cfg.evaluate:
        from model import Agent
        state = torch.load(cfg.evaluate,map_location='cpu',weights_only=True)
        agent = Agent.from_checkpoint(state,cfg.device)
        metrics = evaluate(agent,f,cfg.test_seeds,cfg,order=cfg.eval_order,dataset=dataset)
        print(json.dumps(dict(topology=meta,training_topology=state['topology'],**metrics),allow_nan=False))
    else:
        if dataset:
            meta["validation_sha256"] = dataset.digest
        train(cfg,f,meta,dataset)


if __name__ == '__main__':
    main()
