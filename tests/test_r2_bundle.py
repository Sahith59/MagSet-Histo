import importlib.util
import unittest

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("timm") is None:
    raise unittest.SkipTest("PyTorch and timm are optional for lightweight checks")
import torch
from torch import nn

from magset.r2_bundle import Bundle, pick


class Recorder(nn.Module):
    def forward(self, x):
        self.seen = x
        return x


class BundleTests(unittest.TestCase):
    def test_tile_mosaic_round_trip_is_identity_and_places_tiles_row_major(self):
        side, c = 16, 3
        tiles = torch.zeros(6, 9 + side * side, c)
        for t in range(6):
            tiles[t, 9:] = t
        tap = Recorder()
        out = Bundle._tapped(tiles, tap, (2, 3))
        torch.testing.assert_close(out, tiles)
        grid = tap.seen.reshape(1, 2 * side, 3 * side, c)[0, :, :, 0]
        self.assertEqual(grid[0, 0].item(), 0)
        self.assertEqual(grid[0, 3 * side - 1].item(), 2)
        self.assertEqual(grid[2 * side - 1, 0].item(), 3)
        self.assertEqual(grid[side, 2 * side].item(), 5)

    def test_tap_output_lies_on_the_gradient_path(self):
        tokens = torch.randn(1, 9 + 4, 5, requires_grad=True)
        tap = Recorder()
        out = Bundle._tapped(tokens, tap, None)
        tap.seen.retain_grad()
        out[:, 9:].sum().backward()
        self.assertTrue(torch.all(tap.seen.grad == 1))

    def test_pick_selects_one_or_several_readouts(self):
        x = torch.arange(2 * 9 * 4, dtype=torch.float32).reshape(2, 9, 4)
        self.assertEqual(pick(x, 6).shape, (2, 4))
        self.assertEqual(pick(x, [0, 2]).shape, (2, 8))
        torch.testing.assert_close(pick(x, [0, 2])[:, 4:], x[:, 2])


if __name__ == "__main__":
    unittest.main()


class GradTapTests(unittest.TestCase):
    def test_tap_makes_frozen_tokens_differentiable(self):
        from magset.r2_bundle import GradTap
        tokens = torch.randn(1, 4, 3)
        out = GradTap()(tokens)
        (out * 2).sum().backward()
        torch.testing.assert_close(out.grad, torch.full_like(tokens, 2.))


class LangViewTests(unittest.TestCase):
    def test_lang_view_is_the_center_crop_of_the_squashed_photo(self):
        import numpy as np
        from PIL import Image
        from magset.r2_bundle import lang_view
        photo = Image.fromarray(np.random.default_rng(0).integers(0, 256, (460, 700, 3), dtype=np.uint8))
        view = lang_view(photo, 256, 224)
        squashed = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR))
        self.assertEqual(view.size, (224, 224))
        np.testing.assert_array_equal(np.asarray(view), squashed[16:240, 16:240])
        self.assertEqual(lang_view(photo, 512, 448).size, (448, 448))

    def test_lang_cam_box_covers_the_central_87_5_percent(self):
        bundle = Bundle.__new__(Bundle)
        bundle.keys = {"lang/uni_vec", "lang/uni_tok"}
        self.assertEqual(bundle.cam_box(700, 460), (700 / 16, 460 / 16, 700 * 15 / 16, 460 * 15 / 16))
        bundle.keys = {"field/uni_vec"}
        self.assertEqual(bundle.cam_box(700, 460), (0, 0, 700, 460))
