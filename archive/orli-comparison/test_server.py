"""Small input/response smoke checks, without loading weights."""
import base64
from io import BytesIO
import unittest

from PIL import Image

from server import decode_image


class DecodeImageTest(unittest.TestCase):
    def test_png_data_url(self):
        im = Image.new("RGB", (12, 7), "white")
        buf = BytesIO()
        im.save(buf, format="PNG")
        decoded = decode_image("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
        self.assertEqual(decoded.size, (12, 7))
        self.assertEqual(decoded.mode, "RGB")

    def test_reject_non_image(self):
        with self.assertRaises(ValueError):
            decode_image("file:///private/input.png")

    def test_reject_invalid_base64(self):
        with self.assertRaises(ValueError):
            decode_image("data:image/png;base64,not base64!")


if __name__ == "__main__":
    unittest.main()
