"""Asynchronous row collector. Neither forced abort nor STOP is an L1 action."""
from collections import Counter
import random
import torch

from replay import Event, Trajectory, freeze, subset


def source(warm, epsilon, evaluate):
    if evaluate:
        return 'greedy'
    if warm:
        return 'heuristic' if random.random() < .8 else 'random'
    if random.random() >= epsilon:
        return 'greedy'
    return 'heuristic' if random.random() < .5 else 'random'


def choose(q, costs, sources, high=False, warm=False, threshold=False, cutoff=.20):
    greedy = q.argmax(1)
    best = costs.argmin(1)
    if high and threshold and not warm:
        best = best.masked_fill(costs.amin(1) > cutoff, q.size(1)-1)
    legal = q.isfinite()
    if high and warm:
        legal[:, -1] = False
    # Evaluation must not advance the training RNG.
    draw = (torch.rand_like(q).masked_fill(~legal,-1).argmax(1)
            if 'random' in sources else greedy)
    codes = torch.tensor([{'greedy':0,'heuristic':1,'random':2}[s] for s in sources],device=q.device)
    action = torch.where(codes==0, greedy, torch.where(codes==1,best,draw))
    if not q.gather(1, action[:,None]).isfinite().all():
        raise FloatingPointError('Selected an invalid action or nonfinite Q')
    return action, action == greedy


class Collector:
    def __init__(self, features, env, agent, replay=None, warm=False, epsilon=0.,
                 threshold=False, version=0, eval_order='learned', monitor=None):
        self.f, self.e, self.agent = features, env, agent
        self.warm, self.epsilon, self.threshold = warm, epsilon, threshold
        self.version = version
        self.training = replay is not None
        self.monitor = monitor
        if eval_order not in ('learned','small-first','small-first-stop') or (self.training and eval_order != 'learned'):
            raise ValueError('Fixed ordering is for evaluation only')
        self.eval_order = eval_order
        self.logs = Counter()
        self.steps = 0
        if not env.optional_abort:
            raise ValueError('v8 requires optional_abort=True')
        self.trajectories = [Trajectory(replay,env.slots) for _ in range(env.B)] if self.training else []
        self.lock = torch.full_like(env.slot,-1)
        self.prune = torch.zeros_like(env.pending)
        self.owned = torch.zeros_like(env.active)
        self.queue = env.zeros(env.B,32)
        self.sources = ['greedy']*env.B
        self.shared = None
        self.snapshots = [None]*env.B

    def record(self, indices, low, action, greedy):
        if not self.training:
            return
        data = freeze(low) if low is not None else [None]*len(indices)
        meta = torch.stack((indices,action,greedy.long(),self.e.slot[indices]),1).tolist()
        for (r,a,g,t), state in zip(meta,data):
            if state is None and a == self.e.width:
                a = -1
            event = Event(self.snapshots[r],state,a,t,bool(g),self.sources[r],self.version)
            if hasattr(self.e,'traffic_seeds'):
                event.traffic_seed = self.e.traffic_seeds[r]
            self.trajectories[r].record(event)

    def schedule(self):
        e = self.e
        ready = e.ready()
        locked = self.lock == e.slot
        r = (ready & ~locked & ~self.prune.any(1)).nonzero().flatten()
        selected = torch.zeros_like(e.selected)
        decision = torch.zeros_like(ready)
        if len(r):
            h = self.f.high_snapshot(e,r)
            self.prune[r] = e.pending[r] & ~h['eligible']
            # Drain impossible jobs before creating the actual decision snapshot.
            run = ~self.prune[r].any(1) & h['eligible'].any(1)
            r = r[run]
            if len(r):
                h = subset(h,run)
                if self.monitor is None:
                    q,tokens,score = self.agent(self.f,h)
                else:
                    info = {}
                    q,tokens,score = self.agent(self.f,h,diagnostics=info)
                    self.monitor.observe(q,score,**info)
                sources = [source(self.warm,self.epsilon,not self.training) for _ in range(len(r))]
                if self.eval_order != 'learned':
                    # Keep contextual tokens and greedy L1 for both controls.
                    action = score.masked_fill(~h['eligible'],torch.inf).argmin(1)
                    if self.eval_order == 'small-first-stop':
                        action = action.masked_fill(score.amin(1)>self.agent.high.threshold,e.width)
                    g = action == q.argmax(1)
                else:
                    action,g = choose(q,score,sources,True,self.warm,self.threshold,self.agent.high.threshold)
                stop = action == e.width
                self.lock[r[stop]] = e.slot[r[stop]]
                safe_index = action.masked_fill(stop,0)
                self.queue[r] = self.agent.high.remaining(tokens,h['eligible'],safe_index)
                selected[r] = safe_index
                decision[r] = ~stop
                if self.shared is None:
                    self.shared = {k:v.new_zeros((e.B,*v.shape[1:])) for k,v in h.items()}
                for k,v in h.items():
                    self.shared[k][r] = v
                saved = freeze(h) if self.training else [None]*len(r)
                for i,j in enumerate(r.tolist()):
                    self.snapshots[j] = saved[i]
                    self.sources[j] = sources[i]
                    self.logs['h_'+(self.eval_order if self.eval_order != 'learned' else sources[i])] += 1
                for i in stop.nonzero().flatten().tolist():
                    self.logs['stop_'+(self.eval_order if self.eval_order != 'learned' else sources[i])] += 1
                self.record(r,None,action,g)
        draining = ready & (self.lock==e.slot)
        invalid = ready & self.prune.any(1)
        force = invalid | draining
        if force.any():
            choices = torch.where(draining[:,None],e.pending,self.prune)
            selected[force] = choices.long().argmax(1)[force]
            self.prune[e.rows[invalid],selected[invalid]] = False
            self.logs['dp_high'] += int(invalid.sum())
            for slot in e.slot[draining].tolist():
                self.logs[f'dropped_slot_{slot}'] += 1
        self.owned[ready] = decision[ready]
        e.select(selected,ready)

    @torch.no_grad()
    def step(self):
        e = self.e
        self.schedule()
        raw = e.action_mask()
        action = torch.full_like(e.selected,e.special)
        r = (self.owned & e.active & ~e.complete).nonzero().flatten()
        if len(r):
            low = self.f.low_snapshot(e,r,raw)
            valid = low['mask'].any(1)
            self.logs['dp_low'] += int((~valid).sum())
            r = r[valid]
            if len(r):
                low = subset(low,valid)
                current = subset(self.shared,r)
                # Preserve the exact live counters for load-balancing tie breaks.
                current.update(live_dc=e.live_dc[r], live_edge=e.live_edge[r,:e.E])
                q,cost = self.agent(self.f,current,low,self.queue[r])
                sources = [self.sources[i] for i in r.tolist()]
                chosen,g = choose(q,cost,sources)
                action[r] = chosen
                self.record(r,low,chosen,g)
                self.logs['ll_actions'] += len(r)
        reward,end = e.step(action,raw)
        if self.training:
            for j in (end & self.owned).nonzero().flatten().tolist():
                self.trajectories[j].resolve(reward[j].item())
        self.owned &= ~end
        e.advance_empty_slots()
        self.steps += 1

    def run(self, after_step=None):
        while not self.e.done.all():
            self.step()
            if after_step is not None:
                after_step(self)
        for trajectory in self.trajectories:
            trajectory.finish()
        m = self.e.metrics()
        assert torch.equal(m['requests'],self.e.resolved)
        assert torch.equal(self.e.reward_bank.sum((1,2)),m['accepted'])
        return m
