import itertools
import unittest

import torch
import torch.nn.functional as F

from align.evaluation.bootstrap import bootstrap_ci
from align.evaluation.probes import accuracy, linear_probe
from align.evaluation.retrieval import (caption_to_photo_ranks, coco_recall, photo_to_caption_ranks,
                                        recall_by_collection_size)
from align.evaluation.similarity import cka, mutual_knn
from align.model.sail import SAILLayer


class TestRetrieval(unittest.TestCase):
    def test_perfect_match(self):
        image = torch.eye(4)
        text = image.repeat_interleave(5, dim=0)  # 5 identical captions per photo
        self.assertEqual(set(coco_recall(image, text, ks=(1,)).values()), {100.0})

    def test_ties_count_as_misses(self):
        # photo 0's own captions score 0.5; one caption of photo 1 also scores 0.5 with photo 0
        similarity = torch.zeros(2, 10)
        similarity[0, :5], similarity[0, 5] = 0.5, 0.5
        similarity[1, 5:] = 0.9
        self.assertEqual(photo_to_caption_ranks(similarity).tolist(), [1, 0])
        # caption 0 ties between both photos: a miss
        similarity[1, 0] = 0.5
        self.assertEqual(caption_to_photo_ranks(similarity)[0].item(), 1)

    def test_recall_by_size_matches_brute_force(self):
        # 6 photos; for each caption, average R@1 over every collection of 3 photos that holds its own photo
        g = torch.Generator().manual_seed(0)
        image, text = F.normalize(torch.randn(6, 4, generator=g), dim=-1), F.normalize(torch.randn(30, 4, generator=g), dim=-1)
        similarity = image @ text.T
        hits = []
        for c in range(30):
            own, others = c // 5, [p for p in range(6) if p != c // 5]
            for rest in itertools.combinations(others, 2):
                hits.append(float(all(similarity[p, c] < similarity[own, c] for p in rest)))
        expected = 100 * sum(hits) / len(hits)
        got = recall_by_collection_size(caption_to_photo_ranks(similarity), 6, [3], k=1)[0]
        self.assertAlmostEqual(got, expected, places=3)


class TestProbe(unittest.TestCase):
    def test_separable_classes(self):
        g = torch.Generator().manual_seed(0)
        y = torch.arange(200) % 3
        x = F.one_hot(y, 3).float() * 4 + torch.randn(200, 3, generator=g)
        self.assertGreater(accuracy(linear_probe(x, y)(x), y), 0.95)


class TestSimilarity(unittest.TestCase):
    def test_a_rotated_space_is_the_same_space(self):
        g = torch.Generator().manual_seed(0)
        a = torch.randn(200, 16, generator=g)
        rotation, _ = torch.linalg.qr(torch.randn(16, 16, generator=g))
        self.assertAlmostEqual(mutual_knn(a, a @ rotation), 1.0, places=5)
        self.assertAlmostEqual(cka(a, 3 * a @ rotation), 1.0, places=4)

    def test_unrelated_spaces_score_low(self):
        g = torch.Generator().manual_seed(0)
        a, b = torch.randn(500, 16, generator=g), torch.randn(500, 16, generator=g)
        self.assertLess(mutual_knn(a, b), 0.1)
        self.assertLess(cka(a, b), 0.1)


class TestBootstrap(unittest.TestCase):
    def test_interval_holds_the_mean_and_shrinks_with_more_data(self):
        g = torch.Generator().manual_seed(0)
        small, large = (torch.rand(n, generator=g) < 0.3 for n in (200, 20000))
        lo_s, hi_s = bootstrap_ci(small)
        lo_l, hi_l = bootstrap_ci(large)
        self.assertTrue(lo_s < small.float().mean() < hi_s and lo_l < large.float().mean() < hi_l)
        self.assertLess(hi_l - lo_l, (hi_s - lo_s) / 5)  # 100x the data: about 10x narrower

    def test_clusters_widen_the_interval(self):
        # 5 identical copies of each item are 1 piece of evidence, not 5
        g = torch.Generator().manual_seed(0)
        values = (torch.rand(400, generator=g) < 0.5).repeat_interleave(5)
        lo_naive, hi_naive = bootstrap_ci(values)
        lo, hi = bootstrap_ci(values, torch.arange(400).repeat_interleave(5))
        self.assertGreater(hi - lo, 1.8 * (hi_naive - lo_naive))


class TestSAIL(unittest.TestCase):
    def test_size_and_output(self):
        layer = SAILLayer()
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 109_109_250)  # as in SAIL's released weights
        out = layer.encode_image(torch.randn(2, 2048))
        self.assertEqual(out.shape, (2, 1024))
        self.assertTrue(torch.allclose(out.norm(dim=-1), torch.ones(2)))


if __name__ == "__main__":
    unittest.main()
