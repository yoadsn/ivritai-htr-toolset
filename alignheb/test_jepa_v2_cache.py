import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from alignheb import jepa_v2_cache as cache
from alignheb.jepa import split
from alignheb.jepa_v2_data import HEIGHT, WIDTH, prepare_line


def test_split_matches_v1():
    for n in range(1, 160):
        assert cache.split_page(f"{n}_p1") == split(f"{n}_p1")


def test_build_and_windows(tmp_path):
    samples = tmp_path / "samples"
    samples.mkdir()
    image = np.full((50, 80), 240, np.uint8)
    image[20:25, 10:70] = 20
    Image.fromarray(image).save(samples / "1_p1.png")
    (samples / "1_p1.xml").write_text(
        '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">'
        '<Page imageFilename="1_p1.png" imageWidth="80" imageHeight="50">'
        '<TextRegion id="r"><TextLine id="l"><Coords points="5,10 75,10 75,35 5,35"/>'
        '</TextLine></TextRegion></Page></PcGts>')
    output = tmp_path / "cache"
    meta = cache.build(samples, output)
    assert len(meta["lines"]) == 1
    windows = cache.Windows("train", output)
    assert windows.pages.tolist() == ["1_p1"]
    strip, _, _, info = prepare_line(Image.fromarray(image),
                                    np.array([[5, 10], [75, 10], [75, 35], [5, 35]]))
    result, body, width = windows.window(0, np.random.default_rng(4))
    assert body == info["body_px_actual_output"]
    assert width == strip.shape[1]
    np.testing.assert_array_equal(result[0, :, :width], strip)
    assert not result[0, :, width:].any()
    images, bodies, widths = windows.batch(3, np.random.default_rng(1))
    assert images.shape == (3, 1, HEIGHT, WIDTH)
    assert images.dtype == np.float32
    assert (bodies == body).all() and (widths == width).all()
    with unittest.TestCase().assertRaises(IndexError):
        windows.window(1, np.random.default_rng())
    assert len(cache.Windows("later", output)) == 0


def test_long_windows_and_integrity(tmp_path):
    strip = np.arange(HEIGHT * (WIDTH + 7), dtype=np.float32).reshape(HEIGHT, -1)
    strip.tofile(tmp_path / "ink.f32")
    (tmp_path / "cache.json").write_text(json.dumps({
        "version": 2, "height": HEIGHT, "dtype": "float32", "size": strip.size,
        "lines": [{"page": "81_p1", "id": "x", "offset": 0, "width": strip.shape[1],
                   "body": 42, "split": "later"}]}))
    w = cache.Windows("later", tmp_path)
    rng = np.random.default_rng(10)
    expected_rng = np.random.default_rng(10)
    x = int(expected_rng.integers(8))
    image, body, width = w.window(0, rng)
    np.testing.assert_array_equal(image[0], strip[:, x:x + WIDTH])
    assert (body, width) == (42, WIDTH)
    assert w.batch(0, rng)[0].shape == (0, 1, HEIGHT, WIDTH)
    (tmp_path / "ink.f32").write_bytes(b"")
    with unittest.TestCase().assertRaisesRegex(ValueError, "Incomplete"):
        cache.Windows("later", tmp_path)


class CacheTests(unittest.TestCase):
    def test_splits(self):
        test_split_matches_v1()

    def test_build(self):
        with tempfile.TemporaryDirectory() as d:
            test_build_and_windows(Path(d))

    def test_long(self):
        with tempfile.TemporaryDirectory() as d:
            test_long_windows_and_integrity(Path(d))
