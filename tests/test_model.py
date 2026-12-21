import unittest

import torch

from align.model import AlignModel
from tests.helpers import IMAGE_DIM, TEXT_DIM, small_config


class TestAlignModel(unittest.TestCase):
    def test_shapes_and_unit_length(self):
        model = AlignModel(small_config())
        image, text = torch.randn(5, IMAGE_DIM), torch.randn(5, TEXT_DIM)
        self.assertEqual(model(image, text).shape, (5, 5))
        for embedding in (model.encode_image(image), model.encode_text(text)):
            self.assertEqual(embedding.shape, (5, 16))
            torch.testing.assert_close(embedding.norm(dim=-1), torch.ones(5))

    def test_logits_are_scaled_and_shifted_similarities(self):
        model = AlignModel(small_config(init_temperature=7.0, init_bias=-3.0))
        image, text = torch.randn(4, IMAGE_DIM), torch.randn(4, TEXT_DIM)
        similarity = model.encode_image(image)[1] @ model.encode_text(text)[2]
        torch.testing.assert_close(model(image, text)[1, 2], 7.0 * similarity - 3.0)

    def test_everything_gets_a_gradient(self):
        model = AlignModel(small_config())
        model(torch.randn(4, IMAGE_DIM), torch.randn(4, TEXT_DIM)).square().sum().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)


if __name__ == "__main__":
    unittest.main()
