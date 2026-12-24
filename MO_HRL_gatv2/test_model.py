"""Integration checks for the v7 model, collector, traces and checkpoint."""
import random
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import torch
from train import ROOT, load, Features, Learner, GPUEnvironment, traffic, Collector, checkpoint, restore, save
from baselines import POLICIES, SuffixMask, run as baseline_run
from model import Agent
from replay import Replay, Event, Trace, Trajectory, freeze, batch_dict
from learner import forward_events


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        random.seed(24)
        torch.manual_seed(24)

    def problem(self, name='nsf_dense_hard', seeds=(103,107), slots=3):
        s = load(ROOT/'env/data'/f'{name}.pt')
        f = Features(s)
        env = GPUEnvironment(s,traffic(s,seeds,slots,7.),7.,debug=True,optional_abort=True)
        return f,env

    @torch.no_grad()
    def test_all_topologies_and_dp(self):
        model = Agent().eval()
        for path in sorted((ROOT/'env/data').glob('*.pt')):
            with self.subTest(path=path.name):
                f,e = self.problem(path.stem)
                h = f.high_snapshot(e,e.rows)
                node,edge = f.graph(h)
                self.assertEqual(node.shape,(2,f.n,25))
                self.assertEqual(edge.shape,(2,f.e,8))
                q,t,score = model(f,h)
                self.assertEqual(q.shape,(2,e.width+1))
                self.assertTrue(torch.equal(q[:,:-1].isfinite(),h['eligible']))
                e.select(score.argmin(1),e.ready())
                raw = e.action_mask()
                l = f.low_snapshot(e,e.rows,raw)
                self.assertTrue(torch.equal(l['mask'],SuffixMask(f.s)(e,raw)))
                ll,_ = model(f,h,l)
                self.assertTrue(torch.equal(ll.isfinite(),l['mask']))
                self.assertTrue(ll.isfinite().any(1).all())

    @torch.no_grad()
    def test_padding_and_frozen_replay(self):
        f,e = self.problem()
        agent = Agent().eval()
        h = f.high_snapshot(e,e.rows)
        q,_,cost = agent(f,h)
        sample = freeze(h)[0]
        # Pad the second row to a different queue width.
        second = {}
        for key,val in h.items():
            x = val[1]
            if key not in ('free','cal','bw','workload'):
                x = torch.cat([x,x[:1]],0)
                if key in ('eligible','hosts'):
                    x[-1] = False
            second[key] = x.numpy()
        padded = batch_dict([second,sample],f.device)
        qp = agent(f,padded)[0]
        torch.testing.assert_close(qp[1,-1],q[0,-1])
        torch.testing.assert_close(qp[1,:e.width],q[0,:-1])
        self.assertTrue(torch.isneginf(qp[1,e.width]))
        e.select(cost.argmin(1),e.ready())
        l = f.low_snapshot(e,e.rows,e.action_mask())
        expected = agent(f,h,l)[0]
        events = [Event(x,y,0,0,True,'greedy',1) for x,y in zip(freeze(h),freeze(l))]
        e.step(expected.argmax(1))
        torch.testing.assert_close(forward_events(agent,f,events),expected)

    @torch.no_grad()
    def test_vnf_id_invariance(self):
        f,e = self.problem()
        model = Agent().eval()
        perm = torch.randperm(len(f.dem))
        topology = dict(f.s,demands=f.dem[perm],processing=f.proc[perm])
        other = Features(topology)
        env = GPUEnvironment(topology,dict(e.traffic,chain=perm.argsort()[e.traffic['chain']]),
                             7.,debug=True,optional_abort=True)
        def query(feat,sim):
            h = feat.high_snapshot(sim,sim.rows)
            q,_,score = model(feat,h)
            sim.select(score.argmin(1),sim.ready())
            l = feat.low_snapshot(sim,sim.rows,sim.action_mask())
            return q,model(feat,h,l)[0]
        torch.testing.assert_close(query(f,e),query(other,env))

    def test_calendar_and_empty_eligible(self):
        f,e = self.problem()
        e.slot.fill_(19)
        e.live_dc[:,0] = f.cap[0] * .5
        e.live_edge[:,0] = f.bw[0] * .5
        for k in (1,5,10,19):
            e.release_dc[:,(19+k)%21,0] = f.cap[0]*.125
            e.release_edge[:,(19+k)%21,0] = f.bw[0]*.125
        cal = e.resource_calendar()[:,[1,5,10,19]]
        h = dict(free=f.cap-e.live_dc,bw=f.bw-e.live_edge[:,:f.e],cal=cal)
        x,edge = f.graph(h)
        expected = torch.tensor([.625,.75,.875,1.])
        torch.testing.assert_close(x[0,f.dc[0],13::3],expected)
        torch.testing.assert_close(edge[0,0,4:],expected)
        f,e = self.problem()
        e.traffic['limit'].zero_()
        rp = Replay()
        Collector(f,e,Agent(),rp).run()
        self.assertEqual(len(rp.high)+len(rp.low),0)
        self.assertEqual(e.accepted.sum().item(),0)

    def test_trace_math_cross_cut_and_terminal(self):
        def event(slot,high=True,greedy=True,reward=0.):
            return Event({},None if high else {},0,slot,greedy,'random',4,reward)
        tr = Trace((event(47,reward=1),event(49,reward=1)),None,50,0.,'terminal')
        self.assertAlmostEqual(tr.returns()[0],-1.46)
        self.assertAlmostEqual(tr.returns(.95)[0],-1.3882)
        self.assertEqual(Trace((event(49),),None,50,0.,'terminal').returns(),(-.5,0.))
        rp = Replay()
        path = Trajectory(rp,50)
        path.record(event(47))
        path.record(event(47,False))
        cut = event(47,False,False)
        path.record(cut)
        path.resolve(1)
        path.record(event(49))
        path.finish()
        self.assertIs(rp.high.data[0].end,cut)
        self.assertEqual(rp.high.data[0].returns(),(0.,1.))
        self.assertEqual(rp.low.data[0].outcome,1.)
        self.assertEqual(rp.low.data[1].events[0].reward,1.)
        self.assertEqual(rp.high.data[-1].returns(),(-.5,0.))

    def test_sixteen_high_and_nonempty_slots(self):
        replay = Replay()
        path = Trajectory(replay,50)
        for i in range(18):
            path.record(Event({},None,-1,i,True,'greedy',1))
        path.finish()
        self.assertEqual(len(replay.high),18)
        self.assertEqual(len(replay.high.data[0].events),16)
        self.assertEqual(replay.high.data[0].end.slot,16)

    def test_collector_matches_reference_baseline(self):
        seeds = (42,43)
        f,e = self.problem(seeds=seeds,slots=5)
        ref,stops,_ = baseline_run(seeds,5,7.,topology=ROOT/'env/data/nsf_dense_hard.pt')
        for threshold in (False,True):
            with self.subTest(threshold=threshold):
                e.reset()
                policy = 'small-balance' + ('-stop' if threshold else '')
                start = POLICIES.index(policy)*len(seeds)
                sl = slice(start,start+len(seeds))
                c = Collector(f,e,Agent(),Replay(),threshold=threshold)
                with patch('collector.source',return_value='heuristic'):
                    c.run()
                # Check per-request outcomes and allocations, not just pooled AR.
                self.assertTrue(torch.equal(e.reward_bank,ref.reward_bank[sl]))
                self.assertEqual(c.logs['stop_heuristic'],int(stops[sl].sum()))
                if threshold:
                    self.assertGreater(c.logs['stop_heuristic'],0)
                for key in ('resolved','cost','accepted_delay','live_dc','live_edge'):
                    torch.testing.assert_close(getattr(e,key),getattr(ref,key)[sl])

    def test_fixed_order_ignores_stop_and_uses_greedy_low(self):
        f,e = self.problem(slots=2)
        class ForcedPolicy(Agent):
            def forward(self, f, high, low=None, queue=None):
                output = super().forward(f,high,low,queue)
                if low is None:
                    output[0][:,-1] = 1e4
                    self.expected_high = output[2].argmin(1)
                else:
                    # Make Q deliberately disagree with the load-balancing preference.
                    output[0][:] = output[1].masked_fill(~low['mask'],-torch.inf)
                    self.expected_low = output[0].argmax(1)
                return output
        agent = ForcedPolicy().eval()
        c = Collector(f,e,agent,eval_order='small-first')
        before = torch.get_rng_state()
        original = e.step
        def check(action,mask):
            active = action != e.special
            if active.any():
                self.assertTrue(torch.equal(action[active],agent.expected_low))
            return original(action,mask)
        with patch.object(e,'step',side_effect=check):
            while not e.done.all():
                ready = e.ready()
                c.step()
                chosen = ready & c.owned
                if chosen.any():
                    self.assertTrue(torch.equal(e.selected[chosen],agent.expected_high))
        self.assertGreater(c.logs['h_small-first'],0)
        self.assertFalse(any(k.startswith('stop_') for k in c.logs))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_traces_against_independent_event_scan(self):
        # Build raw decisions before passing them to Trajectory. The reference
        # scans the original stream, not the stored trace's (possibly wrong) end.
        rng = random.Random(913)
        events = []
        expected_mc = {}
        for j in range(48):
            slot = (j//3)*3
            count = 0 if j%9 == 0 else rng.randint(1,6)
            reward = int(count>0 and rng.random()>.3)
            for k in range(count+1):
                greedy = j<18 or rng.random()>.3
                event = Event({}, {} if k else None, -1 if not count else k,
                              slot,greedy,'random',j,reward if k==count else 0)
                events.append(event)
                if k:
                    expected_mc[id(event)] = reward
        replay = Replay()
        path = Trajectory(replay,50)
        for e in events:
            path.record(e)
        path.finish()
        by_start = {id(t.events[0]):t for t in replay.high.data+replay.low.data}
        self.assertEqual(len(by_start),len(events))
        for i,first in enumerate(events):
            tr = by_start[id(first)]
            if not first.is_high:
                self.assertEqual(tr.outcome,expected_mc[id(first)])
            remaining = 15 if first.is_high else 0
            end = i+1
            while end<len(events):
                nxt = events[end]
                if not nxt.greedy or (nxt.is_high and not remaining):
                    break
                remaining -= int(nxt.is_high)
                end += 1
            stop = events[end] if end<len(events) else None
            self.assertIs(tr.end,stop)
            self.assertEqual(list(map(id,tr.events)),list(map(id,events[i:end])))
            for gamma in (1.,.95):
                # Advance the discount one slot at a time, including empty slots.
                total = 0.
                weight = 1.
                t = first.slot
                for event in events[i:end]:
                    while t<event.slot:
                        total -= weight*.5
                        weight *= gamma
                        t += 1
                    total += weight*event.reward/50
                while t<(stop.slot if stop else 50):
                    total -= weight*.5
                    weight *= gamma
                    t += 1
                actual,discount = tr.returns(gamma)
                self.assertAlmostEqual(actual,total)
                self.assertAlmostEqual(discount,weight if stop else 0.)

    def test_stop_only_one_row(self):
        f,e = self.problem()
        class Policy(Agent):
            def forward(self,f,h,l=None,queue=None):
                result = super().forward(f,h,l,queue)
                if l is None:
                    result[0][:,-1] = -100.
                    if not e.active.any() and not e.resolved.any():
                        result[0][0,-1] = 100.
                return result
        rp = Replay()
        c = Collector(f,e,Policy(),rp)
        c.run()
        self.assertEqual(c.logs['stop_greedy'],1)
        self.assertEqual(c.logs['dropped_slot_0'],int(e.traffic['counts'][0,0]))
        self.assertGreater(e.reward_bank[1,0].sum().item(),0.)
        self.assertGreater(e.reward_bank[0,1:].sum().item(),0.)
        self.assertEqual(sum(t.events[0].action==-1 for t in rp.high.data),1)

    def test_joint_mc_and_checkpoint(self):
        f,e = self.problem(slots=2)
        learner = Learner(f)
        rp = Replay()
        c = Collector(f,e,learner.model,rp,warm=True)
        c.run()
        self.assertEqual(sum(t.events[0].reward for t in rp.high.data+rp.low.data),e.accepted.sum().item())
        learner.update(rp,4)
        old = learner.model.low.value[0].weight.detach().clone()
        learner.start_joint()
        self.assertFalse(torch.equal(old,learner.model.low.value[0].weight))
        self.assertTrue(torch.equal(learner.target.low.value[0].weight,learner.model.low.value[0].weight))
        learner.update(rp,4)
        self.assertTrue(all(p.grad is None for p in learner.target.parameters()))
        self.assertTrue(learner.model.encoder.layers[1].update_edge[0].weight.grad.isfinite().all())
        examples = [t.events[0] for t in rp.low.data[:3]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'last.pt'
            save(checkpoint(learner,SimpleNamespace(),{},2,0,0.,1.),path)
            other = Learner(f)
            restore(other,torch.load(path,weights_only=True))
            torch.testing.assert_close(forward_events(learner.model,f,examples),
                                       forward_events(other.model,f,examples))


if __name__ == '__main__':
    unittest.main()
