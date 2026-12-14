"""Tests use synthetic windows and the supplied parameter arrays only."""
import csv
import unittest
import torch
from distribution import analytic_checks, quantile, seed, crps_mix
from mpf import load_pretrained
from series import DEVICE, SETTINGS, ROOT
from teacher import teacher_pass


class ForecastTests(unittest.TestCase):
    def test_output_controls(self):
        from shape_comparisons import Output, K
        z = torch.randn(17,6)
        m, s, y = torch.randn(17), torch.rand(17)+0.5, torch.randn(17)
        heads = {v: Output(v) for v in ['restricted','paired','atoms','free']}
        self.assertEqual([sum(p.numel() for p in v.parameters()) for v in heads.values()],
                         [163,163,435,197])
        torch.testing.assert_close(heads['paired'](z,m,s,y),heads['free'](z,m,s,y))
        with torch.no_grad():
            heads['atoms'].body[-1].weight.normal_(0,0.3)
            heads['restricted'].body[-1].weight.normal_(0,0.3)
        raw = heads['atoms'].body(z)
        atoms = m[:,None]+s[:,None]*(raw-raw.mean(1,True))/raw.std(1,unbiased=False,keepdim=True)
        torch.testing.assert_close(atoms.mean(1),m)
        torch.testing.assert_close(atoms.var(1,unbiased=False),s.square())
        direct = (atoms-y[:,None]).abs().mean(1) - 0.5*(atoms[:,:,None]-atoms[:,None,:]).abs().mean((1,2))
        torch.testing.assert_close(heads['atoms'](z,m,s,y), direct)
        perturbed = z.clone()
        perturbed[:,2:5] += 5.
        torch.testing.assert_close(heads['restricted'](z,m,s,y), heads['restricted'](perturbed,m,s,y))

    @classmethod
    def setUpClass(cls):
        seed()

    def test_closed_form(self):
        self.assertLess(max(analytic_checks()), 1e-10)

    @torch.inference_mode()
    def test_models(self):
        self.assertEqual(len(SETTINGS), 15)
        for key, cfg in SETTINGS.items():
            with self.subTest(key=key):
                model = load_pretrained(key)
                self.assertEqual(sum(x.numel() for x in model.head.shape.parameters()), 163)
                x = torch.randn(2, 96, cfg["features"], device=DEVICE)
                origin = torch.tensor([96, 110], device=DEVICE)
                mu, s, z = model(x, origin)
                self.assertEqual(tuple(mu.shape), (2, cfg["horizon"], cfg["features"]))
                p, m, n, u, v = z
                self.assertTrue(((p > 0) & (p < 1) & (s > 0) & (u > 0) & (v > 0)).all())
                torch.testing.assert_close(p * m + (1 - p) * n, mu, atol=3e-6, rtol=2e-5)
                within = p * u.square() + (1 - p) * v.square()
                between = p * (1 - p) * (m - n).square()
                torch.testing.assert_close(within + between, s.square(), atol=3e-6, rtol=2e-5)
                self.assertTrue(torch.isfinite(crps_mix(z, mu)).all())
                for q in (0.05, 0.95):
                    t = quantile(q, z, depth=25)
                    cdf = p * torch.special.ndtr((t - m) / u) + (1 - p) * torch.special.ndtr(
                        (t - n) / v
                    )
                    self.assertLess((cdf - q).abs().max().item(), 1e-4)

    def test_teacher_time_alignment(self):
        x = torch.arange(96.0).reshape(1, 96, 1)
        y = x + 96
        seen = []

        def clock(x, t):
            seen.append(x.clone())
            return x + 96, torch.ones_like(x)

        for view in ["history", "future"]:
            loc, _, target, mask = teacher_pass(clock, x, y, None, torch.tensor([96]), 12, view)
            torch.testing.assert_close(loc, target)
            self.assertTrue(mask.all())
        torch.testing.assert_close(seen[0], x)
        torch.testing.assert_close(seen[1], torch.cat((x[:, 12:], y[:, :12]), 1))

    def test_benchmark_table(self):
        with (ROOT / "results" / "benchmark.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["setting"] for r in rows], list(SETTINGS))
        gains = [100 * (1 - float(r["mpf"]) / float(r["gaussian"])) for r in rows]
        self.assertTrue(min(gains) > 0)
        self.assertAlmostEqual(sum(gains) / len(gains), 1.691, places=3)
        self.assertEqual(sum(float(r["lower95_pct"]) > 0 for r in rows), 12)
        rank = [int(float(r[k])) for r in rows for k in ["mae_rank", "mse_rank"]]
        self.assertEqual(rank.count(1), 24)
        self.assertEqual(rank.count(2), 2)


if __name__ == "__main__":
    unittest.main()
