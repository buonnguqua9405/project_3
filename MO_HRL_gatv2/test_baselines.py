import copy
import unittest

import torch

from baselines import ROOT, GPUEnvironment, SuffixMask, generate_traffic, load, run


class CollectorTests(unittest.TestCase):
    def test_abort_and_stop(self):
        e, stops, pruned = run((42,), slots=6, rate=50, verify=True)
        self.assertTrue(e.done.all())
        self.assertTrue((stops[:-2] == 0).all())
        self.assertTrue((stops[-2:] > 0).all())
        self.assertTrue((stops[-2:] <= e.slots).all())
        self.assertGreater(pruned.sum().item(), 0)

    def test_all_continuations(self):
        """Enumerate raw actions, including those filtered out by the DP."""
        torch.set_num_threads(1)
        s = load(ROOT / 'env/data/nsf_dense_hard.pt')
        # Two paths and two VNFs keep full traversal small.
        for key in ('path_delay', 'path_exists', 'path_indices'):
            s[key] = s[key][:, :, :2].clone()
        dp = SuffixMask(s)
        counts = {'success': 0, 'cut': 0}

        def visit(e):
            raw = e.action_mask()
            keep = dp(e, raw)
            success = False
            for action in raw[0].nonzero().flatten():
                nxt = copy.deepcopy(e)
                reward, end = nxt.step(action.view(1), raw)
                if end.item():
                    counts['success'] += int(reward.item())
                    success |= bool(reward.item())
                else:
                    possible = visit(nxt)
                    if not keep[0, action]:
                        counts['cut'] += 1
                        self.assertFalse(possible)
                    success |= possible
            return success

        for limit in (0.5, 1., 2., 10.):
            t = generate_traffic(s, 1, 1, 5., seed=42)
            t['length'].fill_(2)
            t['limit'].fill_(limit)
            e = GPUEnvironment(s, t, 5., debug=True, optional_abort=False)
            e.select(e.rows, e.ready())
            visit(e)
        self.assertGreater(counts['success'], 0)
        self.assertGreater(counts['cut'], 0)


if __name__ == '__main__':
    unittest.main()
