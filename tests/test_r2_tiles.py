import importlib.util
import unittest

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("PyTorch is optional for lightweight checks")

from magset.r2_tiles import CONCH_GRID, CONCH_TILE, PATCH, UNI_GRID, UNI_TILE, field_box, positions, tile_boxes


class TileGeometryTests(unittest.TestCase):
    def test_uni_tiles_stay_inside_both_photo_sizes_and_span_the_field(self):
        for width, height in ((700, 460), (700, 456)):
            boxes = tile_boxes(width, height, UNI_TILE, UNI_GRID)
            self.assertEqual(len(boxes), 6)
            for left, top, right, bottom in boxes:
                self.assertEqual((right - left, bottom - top), (224, 224))
                self.assertTrue(0 <= left and right <= width and 0 <= top and bottom <= height)
            self.assertEqual(min(b[0] for b in boxes), 0)
            self.assertEqual(max(b[2] for b in boxes), width)
            self.assertEqual(max(b[3] for b in boxes), height)

    def test_tiles_are_row_major(self):
        boxes = tile_boxes(700, 460, UNI_TILE, UNI_GRID)
        self.assertEqual([b[:2] for b in boxes], [(0, 0), (238, 0), (476, 0), (0, 236), (238, 236), (476, 236)])

    def test_conch_tiles_cover_left_and_right_at_native_resolution(self):
        boxes = tile_boxes(700, 460, CONCH_TILE, CONCH_GRID)
        self.assertEqual(boxes, [(0, 6, 448, 454), (252, 6, 700, 454)])
        self.assertEqual(tile_boxes(700, 456, CONCH_TILE, CONCH_GRID)[0][1], 4)

    def test_field_box_is_a_centered_patch_multiple(self):
        for width, height in ((700, 460), (700, 456)):
            left, top, right, bottom = field_box(width, height)
            self.assertEqual(((right - left) % PATCH, (bottom - top) % PATCH), (0, 0))
            self.assertEqual((right - left, bottom - top), (700, 448))
            self.assertLessEqual(abs(top - (height - bottom)), 1)

    def test_oversized_tile_is_rejected(self):
        with self.assertRaises(ValueError):
            positions(200, 224, 1)


if __name__ == "__main__":
    unittest.main()
