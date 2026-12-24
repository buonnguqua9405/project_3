"""Generate batched SFC traffic on the same device as the topology."""

import math

import torch


def generate_traffic(topology, envs=256, slots=50, rate=15., seed=0, holding_max=20):
    if envs < 1 or slots < 1 or not math.isfinite(rate) or rate < 0:
        raise ValueError('Invalid envs, slots or arrival rate')
    if not 1 <= holding_max <= 20:
        raise ValueError('holding_max must be in [1,20]')
    device = topology['capacity'].device
    generator = torch.Generator(device=device).manual_seed(seed)
    counts = torch.poisson(torch.full((envs,slots),float(rate),device=device),
                           generator=generator).long()
    # One host scalar for allocation. No fixed Poisson cap or dropped arrivals.
    width = max(1,int(counts.max()))
    shape = (envs,slots,width)
    def randint(low,high,shape=shape):
        return torch.randint(low,high,shape,device=device,generator=generator)
    def uniform():
        return torch.rand(shape,device=device,generator=generator)
    switches = topology['switch_nodes']
    source_index = randint(0,len(switches))
    dest_index = (source_index+randint(1,len(switches))) % len(switches)
    source,dest = switches[source_index],switches[dest_index]
    length = randint(1,6)
    kinds = len(topology['demands'])
    if kinds < 2:
        raise ValueError('At least two VNF types are required')
    chain = randint(0,kinds,shape+ (5,))
    # Five fixed tensor passes, no request loop; forbid adjacent duplicate types.
    for stage in range(1,5):
        chain[...,stage] = (chain[...,stage-1]+randint(1,kinds)) % kinds
    bw_low,bw_high = topology['metadata'].get('bandwidth_range',[0.,10.])
    bandwidth = (bw_low+uniform()*(bw_high-bw_low)).clamp_min(1e-6)
    sla_class = randint(0,3)
    low = torch.tensor([.75,1.,1.5],device=device)[sla_class]
    high = torch.tensor([1.,1.5,2.2],device=device)[sla_class]
    multiplier = low + uniform()*(high-low)
    distance = topology['hops'][source,dest]
    limit = topology['typical_time'][length,distance] * multiplier
    return dict(counts=counts,source=source,dest=dest,length=length,chain=chain,
                bandwidth=bandwidth,limit=limit,holding=randint(1,holding_max+1),
                valid=torch.arange(width,device=device)[None,None,:]<counts[...,None],
                sla_class=sla_class)


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    from gpu_topology import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topology', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--envs', type=int, default=1)
    parser.add_argument('--slots', type=int, default=50)
    parser.add_argument('--rate', type=float, default=15.)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--holding-max', type=int, default=20)
    args = parser.parse_args()

    topology = load(args.topology, args.device)
    traffic = generate_traffic(topology, args.envs, args.slots, args.rate,
                               args.seed, args.holding_max)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**{name: tensor.cpu() for name, tensor in traffic.items()},
                'arrival_rate': args.rate}, args.out)
    print(f'{args.out}: {int(traffic["counts"].sum())} requests, '
          f'{args.envs} environments, {args.slots} slots per environment')


