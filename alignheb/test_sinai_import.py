import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from alignheb import sinai


class SinaiImportTests(unittest.TestCase):
    def test_jpeg_exif_and_missing_baseline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sinai, "SAMPLES", Path(tmp)):
            image = Path(tmp) / "page.with.dots.jpeg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (40, 30), "white").save(image, exif=exif)
            (Path(tmp) / "page.with.dots.xml").write_text(
                '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">'
                '<Metadata><TranskribusMetadata status="GT"/></Metadata>'
                '<Page imageFilename="page.with.dots.jpeg" imageWidth="30" imageHeight="40">'
                '<TextRegion id="r"><TextLine id="l"><Coords points="0,0 10,0 10,10"/>'
                '<TextEquiv><Unicode>שלום</Unicode></TextEquiv></TextLine></TextRegion>'
                '</Page></PcGts>', encoding="utf-8")
            self.assertEqual(sinai.catalog(), ["page.with.dots"])
            page = sinai.read_page("page.with.dots")
            self.assertEqual(page["image_size_px"], [30, 40])
            self.assertEqual(page["lines"][0]["baseline_px"], [])

    def test_export_matches_without_alignment(self):
        polygon = [[10, 10], [70, 10], [70, 30], [10, 30]]
        baseline = [[10, 25], [70, 25]]
        page = {"image_size_px": [100, 100], "lines": [
            {"id": "p1", "text": "שלום", "polygon_px": polygon, "baseline_px": baseline}]}
        detected = [{"line_id": "line-001", "order": 1, "polygon_px": polygon,
                     "baseline_px": baseline}]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "x.orli.json"
            with patch.object(sinai, "read_page", return_value=page), \
                 patch.object(sinai, "_image", return_value=Image.new("RGB", (100, 100), "white")), \
                 patch.object(sinai, "_orli_cutouts", return_value=(detected, np.ones((100, 100)))), \
                 patch.object(sinai, "sample_path", return_value=output), \
                 patch.object(sinai.visual, "_solve", side_effect=AssertionError("alignment called")):
                record = sinai.export_orli("x")
            self.assertTrue(output.exists())
            self.assertEqual(record["matches"][0]["page_line_id"], "p1")
            self.assertEqual(record["gt_spans"], [[0, 1]])


if __name__ == "__main__":
    unittest.main()
