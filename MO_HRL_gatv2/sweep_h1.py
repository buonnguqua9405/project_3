"""Paired H1-only L2 pilot on a common, fixed replay. Never opens test traffic."""
import argparse
import copy
import json
from pathlib import Path
import random

import torch

from datasets_v1 import Frozen, VAL, train_seed, sha
from train import Features, load, environment, Collector, Learner
from h1_metrics import H1Metrics, paired


def setup(state, f):
    cfg = state['config']
    prior = {k:cfg[k] for k in ('prior_alpha','prior_threshold','prior_clip','residual_bound')}
    l = Learner(f, gamma=cfg['gamma'], **prior)
    l.model.load_state_dict(state['online'])
    l.model.requires_grad_(False)
    h = l.model.high
    torch.nn.init.zeros_(h.advantage[-1].weight)
    for part in (h.fusion,h.value,h.advantage):
        part.requires_grad_(True)
    l.target.load_state_dict(l.model.state_dict())
    l.optimizer = torch.optim.Adam([p for p in l.model.parameters() if p.requires_grad],lr=3e-4)
    l.joint = True
    return l


@torch.no_grad()
def measure(model, f, ds, cfg, order):
    model.eval()
    e = environment(f,ds.seeds,cfg,ds)
    # Keep the full 50-slot horizon and slot features. Only score the prefix.
    monitor = H1Metrics(model.high) if order=='learned' else None
    c = Collector(f,e,model,eval_order=order,monitor=monitor)
    while (e.slot < cfg.prefix).any():
        c.step()
    n = e.traffic['counts'][:,:cfg.prefix].sum(1).tolist()
    a = e.reward_bank[:,:cfg.prefix].sum((1,2)).tolist()
    episodes = [dict(seed=k,requests=x,accepted=int(y),ar=y/x,ar_from_20=None)
                for k,x,y in zip(ds.seeds,n,a)]
    return dict(ar=sum(a)/sum(n),accepted=int(sum(a)),requests=sum(n),episodes=episodes,
                rollout_h1=monitor.result() if monitor else {})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('runs/v8-g1-s1/best.pt'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',type=int,default=100)
    p.add_argument('--prefix',type=int,default=5)
    p.add_argument('--samples',type=int,default=1000)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    cfg = p.parse_args()
    if not 1<=cfg.prefix<=50 or cfg.samples<64 or cfg.updates<1:
        p.error('Invalid prefix, samples or updates')
    cfg.debug,cfg.slots,cfg.rate = False,50,50
    torch.set_num_threads(1)
    torch.manual_seed(1)
    random.seed(1)
    ds = Frozen(VAL)
    state = torch.load(cfg.checkpoint,map_location='cpu',weights_only=True)
    if (state['version']!=8 or state['topology']['validation_sha256']!=ds.digest
            or state['topology']['sha256']!=sha(ds.topology)):
        raise ValueError('Expected a Cogent v8 checkpoint for this validation split')
    cfg.out.mkdir(parents=True,exist_ok=False)
    f = Features(load(ds.topology,cfg.device))
    learner = setup(state,f)
    from replay import Replay
    replay = Replay(cfg.samples,2000)
    seeds = [train_seed(1,i) for i in range(200,208)]
    e = environment(f,seeds,cfg)
    c = Collector(f,e,learner.model,replay,epsilon=.30,threshold=True)
    while len(replay.high)<cfg.samples:
        if e.done.all():
            raise ValueError('Requested replay exceeds available train traffic')
        c.step()
    print('Collected',len(replay.high),'H1 traces in',c.steps,'steps',flush=True)
    report = dict(checkpoint=str(cfg.checkpoint),checkpoint_sha256=sha(cfg.checkpoint),
                  completed=state['completed'],validation_sha256=ds.digest,train_seeds=seeds,
                  prefix=cfg.prefix,samples=cfg.samples,updates=cfg.updates,epsilon=.30,
                  batch=64,branches={})
    start = copy.deepcopy(learner.model.state_dict())
    control = measure(learner.model,f,ds,cfg,'small-first-stop')
    report['V2'] = control
    print('V2',control['ar'],control['accepted'],control['requests'],flush=True)
    for weight in (1.,.1,.01):
        random.seed(17)
        l = setup(state,f)
        l.residual_l2 = weight
        with (cfg.out/f'updates-{weight}.jsonl').open('x') as log:
            for _ in range(cfg.updates):
                stats = l.update(replay,64,high_only=True)
                log.write(json.dumps(stats,allow_nan=False)+'\n')
        for name,value in l.model.state_dict().items():
            if not name.startswith(('high.fusion.','high.value.','high.advantage.')):
                if not torch.equal(start[name],value):
                    raise RuntimeError('Frozen weights changed: '+name)
        result = measure(l.model,f,ds,cfg,'learned')
        result['paired'] = paired(result,control)['ar']
        report['branches'][str(weight)] = result
        print(weight,result['ar'],result['accepted'],result['paired'],result['rollout_h1'],flush=True)
        (cfg.out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
