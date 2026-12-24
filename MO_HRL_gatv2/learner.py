"""Double DQN with cross-level targets, request MC warm-up and Polyak updates."""
import copy
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from model import Agent
from replay import batch_dict


def forward_events(model, f, events, diagnostics=None):
    high = batch_dict([x.high for x in events], f.device)
    low = None if events[0].is_high else batch_dict([x.low for x in events], f.device, False)
    return model(f,high,low,diagnostics=diagnostics)[0]


class Learner:
    def __init__(self, features, gamma=1., baseline=25., scale=50., residual_l2=1., **prior):
        if residual_l2 < 0:
            raise ValueError('residual_l2 must be nonnegative')
        self.residual_l2 = residual_l2
        self.f = features
        self.gamma, self.baseline, self.scale = gamma, baseline, scale
        self.model = Agent(**prior).to(features.device)
        self.target = copy.deepcopy(self.model).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam([
            dict(params=self.model.encoder.parameters(),lr=1e-4),
            dict(params=self.model.high.parameters(),lr=3e-4),
            dict(params=self.model.low.parameters(),lr=3e-4)])
        self.updates = 0
        self.joint = False

    def start_joint(self):
        if self.joint:
            return
        for head in (self.model.high.value,self.model.low.value):
            for p in head.parameters():
                self.optimizer.state.pop(p,None)
            for layer in head:
                if hasattr(layer,'reset_parameters'):
                    layer.reset_parameters()
        self.target.load_state_dict(self.model.state_dict())
        self.joint = True

    @torch.no_grad()
    def targets(self, samples):
        device = self.f.device
        if not self.joint:
            return torch.tensor([x.outcome/self.scale for x in samples],device=device,dtype=torch.float)
        values = torch.tensor([x.returns(self.gamma,self.baseline,self.scale) for x in samples],
                              device=device,dtype=torch.float)
        y = values[:,0].clone()
        for is_high in (True,False):
            ids = [i for i,tr in enumerate(samples) if tr.end is not None and tr.end.is_high == is_high]
            if not ids:
                continue
            events = [samples[i].end for i in ids]
            act = forward_events(self.model,self.f,events).argmax(1,keepdim=True)
            q = forward_events(self.target,self.f,events).gather(1,act).flatten()
            y[ids] += values[ids,1]*q
        return y

    def update(self, replay, batch_size=64, *, high_only=False):
        self.optimizer.zero_grad(set_to_none=True)
        stats = {}
        if high_only and not self.joint:
            raise ValueError('H1 updates require joint targets')
        groups = [] if high_only else [('low',replay.low)]
        if self.joint:
            groups.append(('high',replay.high))
        for level,buffer in groups:
            traces = buffer.sample(batch_size)
            events = [t.events[0] for t in traces]
            y = self.targets(traces)
            info = {} if level=='high' else None
            q = forward_events(self.model,self.f,events,info)
            # Negative one maps to the padded batch's final STOP column.
            action = torch.tensor([x.action for x in events], device=q.device)
            taken = q[torch.arange(batch_size,device=q.device),action]
            loss = F.smooth_l1_loss(taken,y)
            total = loss
            if info is not None:
                # Penalize raw logits: a saturated tanh has no gradient left to recover with.
                valid = q.detach().isfinite()
                penalty = info['raw'].masked_fill(~valid,0.).square().sum(1).mean()
                total = loss + self.residual_l2*penalty
            total.backward()  # accumulate both losses before the shared optimizer step
            lengths = np.array([len(x.events) for x in traces])
            reasons = Counter(t.reason for t in traces)
            span = np.array([(t.end.slot if t.end else t.horizon)-t.events[0].slot for t in traces])
            h = np.array([sum(e.is_high for e in t.events) for t in traces])
            stats[level] = dict(loss=loss.item(),q=taken.detach().mean().item(),
                td=(taken.detach()-y).abs().mean().item(),n=float(lengths.mean()),
                p50=float(np.median(lengths)),p90=float(np.percentile(lengths,90)),
                single=float((lengths==1).mean()),slots=float(span.mean()),
                crosses=float((span>0).mean()),h_events=float(h.mean()),l_events=float((lengths-h).mean()),
                bootstrap_low=sum(t.end is not None and not t.end.is_high for t in traces)/batch_size,
                age=self.updates-sum(x.version for x in events)/batch_size,
                reasons={k:v/batch_size for k,v in reasons.items()}) if self.joint else dict(
                    loss=loss.item(),q=taken.detach().mean().item(),td=(taken.detach()-y).abs().mean().item())
            if info is not None:
                saturated = info['residual'].detach().abs() > .95*self.model.high.bound
                stats[level].update(raw_l2=penalty.item(),
                                    saturation=(saturated & valid).sum().item()/valid.sum().item())
        stats['grad'] = torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.,error_if_nonfinite=True).item()
        self.optimizer.step()
        with torch.no_grad():
            for target,online in zip(self.target.parameters(),self.model.parameters()):
                target.lerp_(online,.005)
        self.updates += 1
        return stats
