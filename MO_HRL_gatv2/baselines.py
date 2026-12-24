"""CPU baselines with the v7 DP mask, immediate abort and optional slot STOP."""
import torch
from check_admission import ROOT, GPUEnvironment, generate_traffic, load
from datasets_v1 import Frozen, VAL

POLICIES = ("fifo-delay", "fifo-balance", "small-delay", "small-balance",
            "small-delay-stop", "small-balance-stop")


class SuffixMask:
    """Relax future contention but filter every suffix hop by current resources."""

    def __init__(self, s):
        self.s = s
        dc = s['dc_nodes']
        pair = (dc[:, None], dc[None, :])
        self.ids = s['path_indices'][pair]
        self.delay = s['path_delay'][pair].double().masked_fill(~s['path_exists'][pair], torch.inf)

    def __call__(self, e, raw):
        s = self.s
        keep = raw[:, :-1].clone()
        length = e.request('length')
        r = (keep.any(1) & (e.stage < length)).nonzero().flatten()
        if not len(r):
            return keep
        dc = s['dc_nodes']
        free = s['capacity'] - e.live_dc[r] - e.temp_dc[r]
        bw = s['bandwidth'] - e.live_edge[r, :e.E] - e.temp_edge[r, :e.E]
        enough = bw + 1e-5 >= e.request('bandwidth')[r, None]
        enough = torch.cat((enough, enough.new_ones(len(r), 1)), 1)
        pair = (dc[None, :], e.request('dest')[r, None])
        ok = enough[torch.arange(len(r))[:, None, None, None], s['path_indices'][pair]].all(-1)
        ok &= s['path_exists'][pair]
        bound = s['path_delay'][pair].double().masked_fill(~ok, torch.inf).amin(-1)
        chain = e.request('chain')[r]
        stage = e.stage[r]
        # Only rows with another VNF need the DC-to-DC matrix.
        multi = (length[r] > stage + 1).nonzero().flatten()
        if len(multi):
            feasible = enough[multi][:, self.ids].all(-1)
            mat = self.delay.masked_fill(~feasible, torch.inf).amin(-1)
            for j in range(4, 0, -1):
                idx = ((stage[multi] < j) & (length[r[multi]] > j)).nonzero().flatten()
                if not len(idx):
                    continue
                rows = multi[idx]
                f = chain[rows, j]
                hosts = (free[rows] + 1e-5 >= s['demands'][f, None]).all(-1)
                tail = (s['processing'][f].double() + bound[rows]).masked_fill(~hosts, torch.inf)
                bound[rows] = (mat[idx] + tail[:, None, :]).amin(-1)
        first = chain[torch.arange(len(r)), stage]
        spent = s['path_delay'][e.current[r, None], dc[None, :]].double()
        spent += (s['processing'][first].double() + bound)[:, :, None]
        slack = e.request('limit')[r].double() - e.delay[r].double()
        keep[r, :e.D * e.K] &= (spent <= slack[:, None, None] + 1e-5).flatten(1)
        return keep


@torch.no_grad()
def run(seeds=(42, 43, 44), slots=50, rate=50., verify=False, topology=None, dataset=None):
    torch.set_num_threads(1)
    if dataset is not None:
        topology, slots, rate = dataset.topology, dataset.meta['slots'], dataset.meta['rate']
        seeds = dataset.seeds
    s = load(topology or ROOT / 'env/data/cogent_dense_hard.pt')
    dp = SuffixMask(s)
    traces = ([dataset.batch([seed]) for seed in seeds] if dataset is not None else
              [generate_traffic(s, 1, slots, rate, seed) for seed in seeds])
    width = max(x['valid'].size(2) for x in traces)

    def pad(x):
        if x.ndim < 3:
            return x
        out = x.new_zeros((*x.shape[:2], width, *x.shape[3:]))
        out[:, :, :x.size(2)] = x
        return out

    t = {k: torch.cat([pad(x[k]) for x in traces] * len(POLICIES)) for k in traces[0]}
    e = GPUEnvironment(s, t, rate, debug=True, optional_abort=True)
    row = e.rows
    policy = row // len(seeds)
    real = torch.arange(5) < t['length'][..., None]
    demands = (s['demands'][t['chain']] * real[..., None]).sum(3)
    scores = (demands / s['capacity'].sum(0)).sum(-1) * t['holding']
    stop_slot = torch.full_like(row, -1)
    stops = torch.zeros_like(row)
    pruned = torch.zeros_like(row)
    while not e.done.all():
        ready = e.ready()
        score = scores[row, e.slot.clamp_max(slots - 1)]
        # Both priorities are fixed within a slot. Lazy DP skips impossible
        # requests in that order, equivalent to taking the first eligible one.
        priority = torch.where((policy < 2)[:, None], torch.arange(width).float(), score)
        index = priority.masked_fill(~e.pending, torch.inf).argmin(1)
        e.select(index, ready)
        raw = e.action_mask()
        keep = dp(e, raw)
        possible = keep.any(1)
        start_stop = (ready & possible & (policy >= 4) & (score[row, index] > .20)
                      & (stop_slot != e.slot))
        stops += start_stop.long()
        stop_slot[start_stop] = e.slot[start_stop]
        draining = stop_slot == e.slot
        forced = e.active & ~e.complete & ~possible & ~draining
        pruned += forced.long()
        if verify:
            # Test-only continuation on an isolated row, never on the live batch.
            for i in forced.nonzero().flatten().tolist():
                verify_abort(e, i)
        dst = torch.cat((s['dc_nodes'].expand(e.B, -1), e.request('dest')[:, None]), 1)
        vnf = e.request('chain')[row, e.stage.clamp_max(4)]
        processing = torch.cat((s['processing'][vnf], torch.zeros(e.B, 1)), 1)
        pair = (e.current[:, None], dst)
        delay = s['path_delay'][pair] + processing[:, :, None]
        link = (e.live_edge[:, :e.E] + e.temp_edge[:, :e.E] +
                e.request('bandwidth')[:, None]) / s['bandwidth']
        link = torch.cat((link, torch.zeros(e.B, 1)), 1)
        peak = link[row[:, None, None, None], s['path_indices'][pair]].amax(-1)
        dc = ((e.live_dc + e.temp_dc + s['demands'][vnf, None]) / s['capacity']).amax(-1)
        peak = torch.maximum(peak, torch.cat((dc, torch.zeros(e.B, 1)), 1)[:, :, None])
        cost = torch.where((policy % 2 == 1)[:, None, None], peak, delay)
        best = cost.flatten(1).masked_fill(~keep, torch.inf).argmin(1)
        action = torch.where(draining | ~possible, e.special, best)
        e.step(action, raw)
        e.advance_empty_slots()

    assert torch.equal(e.resolved, t['counts'].sum(1))
    assert torch.equal(e.accepted, e.reward_bank.sum((1, 2)))
    for i, name in enumerate(POLICIES):
        sl = slice(i * len(seeds), (i + 1) * len(seeds))
        steady_total = int(t['counts'][sl,20:].sum())
        steady = float(e.reward_bank[sl,20:].sum())/steady_total if steady_total else None
        print(name, 'accepted', e.accepted[sl].int().tolist(), 'requests', e.resolved[sl].int().tolist(),
              'stops', stops[sl].tolist(), 'forced', pruned[sl].tolist(),
              'AR', f'{e.accepted[sl].sum()/e.resolved[sl].sum().clamp_min(1):.4%}',
              'AR_from_20', steady)
    return e, stops, pruned


def verify_abort(e, i):
    import copy
    test = copy.copy(e)
    test.B = 1
    test.traffic = {k: v[i:i+1] for k, v in e.traffic.items()}
    for name, value in vars(e).items():
        if isinstance(value, torch.Tensor):
            setattr(test, name, value[i:i+1].clone())
    test.rows.zero_()
    test.optional_abort = False
    for _ in range(7):
        mask = test.action_mask()
        reward, end = test.step(mask.long().argmax(1), mask)
        if end.item():
            assert reward.item() == 0, 'DP rejected a feasible continuation'
            return
    raise AssertionError('Unresolved request')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default=VAL)
    parser.add_argument('--recompute', action='store_true', help='Replay all traces using PyTorch')
    options = parser.parse_args()
    frozen = Frozen(options.dataset)
    if options.recompute:
        run(dataset=frozen)
    else:
        for name, stats in frozen.entry['baselines'].items():
            print(name, 'AR', format(stats['ar'],'.4%'), 'AR_from_20', format(stats['ar_from_20'],'.4%'))
