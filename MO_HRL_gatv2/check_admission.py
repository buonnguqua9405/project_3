"""Paired admission thresholds for Small-first + Min Delay on Cogent Dense Hard."""
import argparse
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'env'))
from gpu_env import GPUEnvironment
from gpu_topology import load
from request_gen import generate_traffic

SEEDS = (42, 43, 44)
LIMITS = (float('inf'), 0.10, 0.20, 0.30)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    s = load(ROOT / 'env/data/cogent_dense_hard.pt')
    traces = [generate_traffic(s, envs=1, slots=50, rate=50., seed=i) for i in SEEDS]
    width = max(t['valid'].shape[2] for t in traces)

    def pad(x):
        if x.ndim < 3:
            return x
        out = x.new_zeros((*x.shape[:2], width, *x.shape[3:]))
        out[:, :, :x.shape[2]] = x
        return out

    t = {k: torch.cat([pad(a[k]) for a in traces] * len(LIMITS)) for k in traces[0]}
    e = GPUEnvironment(s, t, arrival_rate=50., debug=True, optional_abort=True)
    row = e.rows
    thresholds = torch.tensor(LIMITS).repeat_interleave(len(SEEDS))
    real = torch.arange(5) < t['length'][..., None]
    total = (s['demands'][t['chain']] * real[..., None]).sum(3)
    scores = (total / s['capacity'].sum(0)).sum(-1) * t['holding']
    rejected = torch.zeros(e.B, dtype=torch.long)
    while not e.done.all():
        ready = e.ready()
        score = scores[row, e.slot.clamp_max(e.slots - 1)]
        index = score.masked_fill(~e.pending, torch.inf).argmin(1)
        e.select(index, ready)
        raw = e.action_mask()
        possible = raw[:, :-1].any(1)
        # Voluntary rejection only before the first placement, never after completion.
        reject = ready & possible & (score[row, index] > thresholds)
        rejected += reject.long()
        dst = torch.cat((s['dc_nodes'].expand(e.B, -1), e.request('dest')[:, None]), 1)
        vnf = e.request('chain')[row, e.stage.clamp_max(4)]
        processing = torch.cat((s['processing'][vnf], torch.zeros(e.B, 1)), 1)
        delay = s['path_delay'][e.current[:, None], dst] + processing[:, :, None]
        best = delay.flatten(1).masked_fill(~raw[:, :-1], torch.inf).argmin(1)
        action = torch.where(reject | ~possible, e.special, best)
        e.step(action, raw)
        e.advance_empty_slots()

    assert torch.equal(e.resolved, t['counts'].sum(1))
    assert torch.equal(e.accepted, e.reward_bank.sum((1, 2)))
    for limit, accepted, n, dropped in zip(LIMITS, e.accepted.reshape(len(LIMITS), -1),
                                           e.resolved.reshape(len(LIMITS), -1),
                                           rejected.reshape(len(LIMITS), -1)):
        print(limit, 'accepted', accepted.int().tolist(), 'requests', n.int().tolist(),
              'voluntary', dropped.tolist(), 'AR', f'{accepted.sum()/n.sum():.4%}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm', action='store_true', help='Use the independent seeds 101-106.')
    if parser.parse_args().confirm:
        SEEDS = tuple(range(101, 107))
        LIMITS = (float('inf'), 0.20)
    main()
