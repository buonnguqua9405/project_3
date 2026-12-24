"""Paired evaluation against all six baselines for one topology."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import torch

from datasets_v1 import bind_split
from train import Features, load, evaluate
from model import Agent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',nargs='+',type=Path)
    p.add_argument('--topology')
    p.add_argument('--dataset',help='Defaults to validation. Specify a test file explicitly for final evaluation.')
    p.add_argument('--test-seeds',nargs='+',type=int)
    p.add_argument('--slots',type=int)
    p.add_argument('--rate',type=float)
    p.add_argument('--eval-envs','--envs',type=int,default=16,help='Parallel evaluation traces (default 16)')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--debug',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.out.exists():
        p.error('Choose a new output JSON file')
    frozen = bind_split(args,p)
    if args.eval_envs<1:
        p.error('--eval-envs must be positive')
    path = frozen.topology
    methods = {}
    for name,ref in frozen.entry['baselines'].items():
        by_seed = {row['seed']:row for row in ref['episodes']}
        rows = [by_seed[k] for k in args.test_seeds]
        report = dict(episodes=rows)
        for suffix in ('','_from_20'):
            n = sum(x['requests'+suffix] for x in rows)
            a = sum(x['accepted'+suffix] for x in rows)
            report.update({'requests'+suffix:n,'accepted'+suffix:a,'ar'+suffix:a/n if n else None})
        methods[name] = report
    features = Features(load(path,args.device))
    results = []
    groups = defaultdict(dict)
    for ckpt in args.checkpoints:
        state = torch.load(ckpt,map_location='cpu',weights_only=True)
        agent = Agent.from_checkpoint(state,args.device)
        seed, gamma = state['config']['seed'],state['config']['gamma']
        if seed in groups[gamma]:
            raise ValueError('Only one checkpoint per (gamma, model seed)')
        metrics = evaluate(agent,features,args.test_seeds,args,dataset=frozen)
        groups[gamma][seed] = metrics['ar']
        paired_results = {}
        for name, ref in methods.items():
            paired_results[name] = {}
            for suffix in ('','_from_20'):
                key = 'ar'+suffix
                differences = {}
                for u,v in zip(metrics['episodes'],ref['episodes']):
                    if u['seed']!=v['seed'] or u['requests'+suffix]!=v['requests'+suffix]:
                        raise ValueError('Inconsistent trace pairing')
                    if u[key] is not None:
                        differences[u['seed']] = 100*(u[key]-v[key])
                vals = list(differences.values())
                paired_results[name][key] = dict(by_seed_pp=differences,
                    mean_pp=statistics.mean(vals) if vals else None,
                    se_pp=statistics.stdev(vals)/len(vals)**.5 if len(vals)>1 else None)
        delta = {name:100*(metrics['ar']-m['ar']) for name,m in methods.items()}
        steady = {name:100*(metrics['ar_from_20']-m['ar_from_20']) for name,m in methods.items()}
        results.append(dict(checkpoint=str(ckpt),version=state['version'],seed=seed,gamma=gamma,delta_pp=delta,
                            delta_from_20_pp=steady,paired=paired_results,**metrics))
    averages = {}
    for gamma, runs in groups.items():
        mean = statistics.mean(runs.values())
        ar20 = [m['ar_from_20'] for m in results if m['gamma']==gamma]
        averages[gamma] = dict(mean_from_20=statistics.mean(ar20),
                               sd_from_20=statistics.stdev(ar20) if len(ar20)>1 else None,mean=mean,sd=statistics.stdev(runs.values()) if len(runs)>1 else None,
                               delta_pp={name:100*(mean-m['ar']) for name,m in methods.items()})
    paired = {seed:100*(groups[1.][seed]-groups[.95][seed]) for seed in
              groups[1.].keys() & groups[.95].keys()}
    report = dict(dataset=args.dataset,dataset_sha256=frozen.digest,topology=str(path),slots=args.slots,rate=args.rate,test_seeds=args.test_seeds,
                  baselines=methods,runs=results,by_gamma=averages,gamma_1_minus_095_pp=paired)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('x',encoding='utf8') as out:
        json.dump(report,out,indent=2,allow_nan=False)
    print(args.out,averages)


if __name__ == '__main__':
    main()
