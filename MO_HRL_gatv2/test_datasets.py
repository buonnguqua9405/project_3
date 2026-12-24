"""Frozen-set contracts. No learned policy is evaluated on the test sets here."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from argparse import ArgumentParser
import torch

from datasets_v1 import Frozen, VAL, TEST, SPLITS, train_seed, bind_split
from train import summary, aggregate, environment, Features, load, evaluate, parse
from build_dataset import verify, DIRECTORY


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.val = Frozen(VAL)
        cls.features = Features(load(cls.val.topology))

    def test_integrity(self):
        verify(DIRECTORY)
        self.assertEqual(len(self.val.seeds),16)
        self.assertEqual(sum(cfg[2] for cfg in SPLITS.values()),146)

    def test_train_stride(self):
        self.assertEqual(train_seed(2,0),30200000)
        self.assertEqual(train_seed(1,99999)+1,train_seed(2,0))
        with self.assertRaises(ValueError):
            train_seed(1,100000)

    def test_loader_does_not_regenerate(self):
        seeds = self.val.seeds[:2][::-1]
        cfg = SimpleNamespace(slots=50,rate=50,debug=True)
        with patch('train.generate_traffic', side_effect=AssertionError('redrew trace')):
            e = environment(self.features,seeds,cfg,self.val)
        for i,k in enumerate(seeds):
            t = self.val.by_seed[k]
            mask = e.traffic['valid'][i]
            for field in ('chain','limit','dest','source','length','holding','sla_class','bandwidth'):
                self.assertTrue(torch.equal(e.traffic[field][i][mask],t[field]))
            self.assertTrue(torch.equal(mask.sum(1),t['counts']))
        # Include index 20 and exclude 19 even when both slots have arrivals.
        e.reward_bank[:,19:21] = e.traffic['valid'][:,19:21].float()
        e.resolved = e.traffic['counts'].sum(1).float()
        e.accepted = e.reward_bank.sum((1,2))
        m = aggregate(summary(e))
        expected = int(e.traffic['counts'][:,20:].sum())
        self.assertEqual(m['requests_from_20'],expected)
        self.assertEqual(m['ar_from_20'],int(e.traffic['counts'][:,20].sum())/expected)

    def test_evaluation_default_and_batches(self):
        with patch('sys.argv',['train.py','--evaluate','model.pt','--envs','3']):
            cfg,ds = parse()
        self.assertEqual(ds.digest,self.val.digest)
        self.assertEqual((cfg.envs,cfg.eval_envs),(3,16))
        for size,expected in [(16,[16]),(6,[6,6,4])]:
            cfg.eval_envs = size
            with patch('train.Collector') as collector:
                collector.return_value.logs = {}
                result = evaluate(torch.nn.Identity(),self.features,cfg.test_seeds,cfg,dataset=ds)
                self.assertEqual([c.args[1].B for c in collector.call_args_list],expected)
                self.assertEqual([r['seed'] for r in result['episodes']],self.val.seeds)

    def test_test_requires_explicit_dataset(self):
        cfg = SimpleNamespace(dataset=None,rate=70,slots=None,topology=None,test_seeds=None)
        with patch.object(ArgumentParser,'error',side_effect=ValueError):
            with self.assertRaises(ValueError):
                bind_split(cfg,ArgumentParser())
        cfg.dataset = 'test_cogent_hard_r70'
        ds = bind_split(cfg,ArgumentParser())
        self.assertEqual(ds.meta['role'],'test')
        self.assertEqual(cfg.test_seeds,ds.seeds)

    def test_training_rejects_test(self):
        cfg = SimpleNamespace(dataset=TEST,rate=None,slots=None,topology=None,validation=None)
        with patch.object(ArgumentParser,'error',side_effect=ValueError) as err:
            with self.assertRaises(ValueError):
                bind_split(cfg,ArgumentParser(),training=True)
            self.assertIn('Test files',err.call_args.args[0])

    def test_frozen_default(self):
        cfg = SimpleNamespace(dataset=None,rate=None,slots=None,topology=None,validation=None)
        ds = bind_split(cfg,ArgumentParser(),training=True)
        self.assertEqual(ds.digest,self.val.digest)
        self.assertEqual((cfg.topology,cfg.rate,cfg.slots,cfg.validation),
                         ('cogent_dense_hard',50,50,16))


if __name__ == '__main__':
    unittest.main()
