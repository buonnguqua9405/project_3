"""Greedy H1 diagnostics. Accumulate on device over validation batches."""
import torch
import numpy as np


class H1Metrics:
    def __init__(self, high):
        self.high = high
        self.sums = None

    @torch.no_grad()
    def observe(self, q, score, raw, prior, residual):
        h = self.high
        mask = torch.nn.functional.pad(score.isfinite(), (0,1), value=True)
        count = mask.sum(1)
        minimum, first = score.min(1)
        action = q.argmax(1)
        stop = action == score.size(1)
        chosen = score.gather(1, action.masked_fill(stop,0)[:,None]).flatten()
        rule_stop = minimum > h.threshold
        ratio_ok = ~stop & (minimum > 0)
        radius = 2*h.bound/h.alpha
        invalid = torch.where(stop, minimum < h.threshold-radius-1e-5,
                              (chosen > minimum+radius+1e-5) |
                              (minimum > h.threshold+radius+1e-5))
        invalid |= ((~q.isfinite() | (residual.abs() > h.bound+1e-7)) & mask).any(1)
        sat = residual.abs() > .95*h.bound

        def std(x):
            mean = x.masked_fill(~mask,0).sum(1)/count
            return (((x-mean[:,None]).square().masked_fill(~mask,0).sum(1)/count).sqrt()).sum()

        totals = torch.stack([
            invalid.sum(), count.sum(), stop.sum(), (~stop).sum(), (action==first).sum(),
            ratio_ok.sum(), (chosen/minimum.clamp_min(1e-12)).masked_fill(~ratio_ok,0).sum(),
            (stop==rule_stop).sum(), (action==first.masked_fill(rule_stop,score.size(1))).sum(),
            std(raw), std(prior), std(residual), raw.abs().masked_fill(~mask,0).sum(),
            (sat & mask).sum(), sat[:,-1].sum(),
            (1-(residual/h.bound).square()).masked_fill(~mask,0).sum()
        ]).double()
        self.sums = totals if self.sums is None else self.sums + totals

    def result(self):
        if self.sums is None:
            return {}
        (bad, actions, stops, picks, matches, ratios, ratio_sum, agree, same, raw_std,
         prior_std, res_std, magnitude, sat, stop_sat, grad) = self.sums.tolist()
        if bad:
            raise RuntimeError(f'H1 greedy bounds or finite Q violated on {int(bad)} decisions')
        n = picks + stops
        return dict(decisions=int(n), small_first_match_rate=matches/picks if picks else None,
                    selected_score_ratio=ratio_sum/ratios if ratios else None,
                    stop_agreement_rate=agree/n, rule_match_rate=same/n,
                    raw_advantage_std=raw_std/n, prior_advantage_std=prior_std/n,
                    residual_advantage_std=res_std/n, raw_advantage_abs_mean=magnitude/actions,
                    residual_saturation=sat/actions, stop_saturation=stop_sat/n,
                    residual_grad_mean=grad/actions)


def paired(metrics, reference):
    """Paired differences in percentage points, in addition to pooled AR."""
    left, right = metrics['episodes'], reference['episodes']
    if [x['seed'] for x in left] != [x['seed'] for x in right]:
        raise ValueError('Mismatched evaluation seeds')
    result = {}
    for suffix in ('','_from_20'):
        key = 'ar'+suffix
        deltas = [100*(a[key]-b[key]) for a,b in zip(left,right)
                  if a[key] is not None and b[key] is not None]
        n = len(deltas)
        result[key] = dict(n=n, wins=sum(x>0 for x in deltas),
                           pooled_pp=100*(metrics[key]-reference[key]) if n else None,
                           mean_pp=float(np.mean(deltas)) if n else None,
                           se_pp=float(np.std(deltas,ddof=1)/np.sqrt(n)) if n>1 else None)
    return result
