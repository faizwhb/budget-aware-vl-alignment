import unittest

import torch

from align.judges import Judge


class CountingJudge(Judge):
    """Embeds a text by its length plus batch noise, and records what it was asked to encode"""

    def __init__(self):
        self.seen = []

    def _texts(self, texts):
        self.seen.append(list(texts))
        return torch.tensor([[len(t), 1.0] for t in texts]) + 1e-3 * torch.randn(len(texts), 2)


class TestJudge(unittest.TestCase):
    def test_identical_texts_get_identical_embeddings(self):
        judge = CountingJudge()
        out = judge.embed_texts(["a dog", "a cat on a mat", "a dog"])
        self.assertEqual(judge.seen, [["a dog", "a cat on a mat"]])  # each distinct string encoded once
        self.assertTrue(torch.equal(out[0], out[2]))
        self.assertTrue(torch.allclose(out.norm(dim=-1), torch.ones(3)))


if __name__ == "__main__":
    unittest.main()
