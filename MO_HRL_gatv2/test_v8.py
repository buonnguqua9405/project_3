"""Checks for the v8 policy, evaluation controls and checkpoint format."""
import unittest
from types import SimpleNamespace
import torch

from model import Agent, H1, dueling
from h1_metrics import H1Metrics, paired
from unittest.mock import patch
from train import evaluate, Features, load, check_warmup, Collector, GPUEnvironment, traffic
from learner import Learner
from replay import Replay
from datasets_v1 import Frozen, VAL


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_greedy_bounds_and_monitor(self):
        h = H1()
        monitor = H1Metrics(h)
        gen = torch.Generator().manual_seed(11)
        for _ in range(20):
            score = torch.rand(10000,6,generator=gen)
            raw = torch.randn(10000,7,generator=gen)*.04
            mask = torch.rand(10000,7,generator=gen)>.3
            mask[:,0] = mask[:,-1] = True
            info = {}
            advantage = h.advantages(raw,score,info)
            q = dueling(torch.randn(10000,1,generator=gen),advantage,mask)
            score = score.masked_fill(~mask[:,:-1],torch.inf)
            monitor.observe(q,score,**info)
            m = score.amin(1)
            stop = q.argmax(1)==6
            self.assertTrue((m[stop]>=.16-1e-5).all())
            self.assertTrue((m[~stop]<=.24+1e-5).all())
            picked = score[~stop].gather(1,q[~stop].argmax(1,keepdim=True)).flatten()
            self.assertTrue((picked<=m[~stop]+.04001).all())
        self.assertEqual(monitor.result()['decisions'],200000)

    def test_initial_ties_stop_and_gradient(self):
        h = H1()
        self.assertIsNone(h.advantage[-1].bias)
        score = torch.tensor([[.2,.2],[.21,.5],[.7,.9],[.1,.02]])
        raw = h.advantage(torch.randn(4,3,128)).squeeze(-1)
        self.assertEqual(raw.count_nonzero(),0)
        a = h.advantages(raw,score)
        q = dueling(torch.zeros(4,1),a,torch.ones_like(a,dtype=torch.bool))
        self.assertEqual(q.argmax(1).tolist(),[0,2,2,1])
        q[:,0].sum().backward()
        self.assertGreater(h.advantage[-1].weight.grad.norm(),0)

    def test_versions(self):
        for version in (7,8):
            cfg = dict(prior_alpha=.12,prior_threshold=.19,prior_clip=.7,residual_bound=.001)
            model = Agent(version,**cfg)
            state = dict(version=version,config=cfg,online=model.state_dict())
            high = Agent.from_checkpoint(state,'cpu').high
            raw = torch.tensor([[1.,-1.]])
            a = high.advantages(raw,torch.tensor([[.09]]))
            expected = raw if version==7 else torch.tensor([[.013,-.001]])
            torch.testing.assert_close(a,expected)
            self.assertEqual(high.advantage[-1].bias is None,version==8)

    def test_warmup_check_tolerates_float_ties_only(self):
        def result(match, ar=.4963, n=23242):
            return dict(ar=ar,h1=dict(decisions=n,rule_match_rate=match))
        control = dict(ar=.4962)
        check_warmup(result(1-1/23242),control)
        check_warmup(result(23/24,n=24),control)
        with self.assertRaises(RuntimeError):
            check_warmup(result(.99),control)
        with self.assertRaises(RuntimeError):
            check_warmup(result(.5,n=24),control)

    def test_raw_penalty_masks_padding_and_recovers_saturation(self):
        torch.manual_seed(5)
        s = load(Frozen(VAL).topology)
        f = Features(s)
        e = GPUEnvironment(s,traffic(s,(1,2),2,7.),7.,optional_abort=True)
        learner = Learner(f,residual_l2=1.)
        replay = Replay()
        Collector(f,e,learner.model,replay,warm=True).run()
        learner.start_joint()
        weight = learner.model.high.advantage[-1].weight
        with torch.no_grad():
            weight.normal_(0,.2)
        # Remove the TD signal, leaving only the penalty on the H1 head.
        with patch('learner.F.smooth_l1_loss',side_effect=lambda q,y: (q*0).sum()):
            first = learner.update(replay,4)['high']
            for _ in range(12):
                last = learner.update(replay,4)['high']
        self.assertGreater(first['saturation'],.5)
        self.assertLess(last['raw_l2'],first['raw_l2']*.9)
        with self.assertRaises(ValueError):
            Learner(f,residual_l2=-1.)

    def test_warmup_equivalence_real_validation(self):
        ds = Frozen(VAL)
        f = Features(load(ds.topology))
        seeds = ds.seeds[:2]
        # Keep the first two slots in a private in-memory copy only.
        class Prefix:
            digest = ds.digest
            def batch(self, seeds, device):
                return {k:v[:,:2] for k,v in ds.batch(seeds,device).items()}
        model = Agent()
        cfg = SimpleNamespace(eval_envs=2,rate=50,debug=True)
        v2,v3 = [evaluate(model,f,seeds,cfg,order,Prefix())
                 for order in ('small-first-stop','learned')]
        self.assertEqual(v2['episodes'],v3['episodes'])
        self.assertEqual(v3['h1']['rule_match_rate'],1.)
        self.assertEqual(v3['h1']['residual_grad_mean'],1.)
        self.assertEqual(paired(v3,v2)['ar']['pooled_pp'],0.)
        self.assertIsNone(paired(v3,v2)['ar_from_20']['pooled_pp'])
