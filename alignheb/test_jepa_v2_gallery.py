import base64
import unittest

import numpy as np

from alignheb.jepa_v2 import HEIGHT, sample_masks
from alignheb.jepa_v2_cache import Windows
from alignheb.jepa_v2_gallery import pack_vectors, replay


class GalleryTests(unittest.TestCase):
    def test_replay_matches_training_batch_and_masks(self):
        windows = object.__new__(Windows)
        widths = [200, 384, 420, 600]
        arrays = [np.random.default_rng(i).random((HEIGHT, w), dtype=np.float32)
                  for i, w in enumerate(widths)]
        windows.ink = np.concatenate([x.ravel() for x in arrays])
        offset = 0
        windows.lines = []
        for i, (width, array) in enumerate(zip(widths, arrays)):
            windows.lines.append(dict(page=f'p{i}', id=f'l{i}', width=width,
                                      offset=offset, body=30 + i))
            offset += array.size
        replayed = replay(windows, steps=(1, 3, 7))
        rng, mask_rng = np.random.default_rng(731), np.random.default_rng(732)
        for step in range(1, 8):
            images, body, widths = windows.batch(8, rng)
            masks = sample_masks(body, widths, mask_rng)
            if step in (1, 3, 7):
                batch = next(b for b in replayed if b['step'] == step)
                np.testing.assert_array_equal(batch['images'], images)
                np.testing.assert_array_equal(batch['hidden'], masks)
                for image, record in zip(images, batch['records']):
                    i = int(record['page'][1:])
                    count = min(record['width'], 384)
                    np.testing.assert_array_equal(image[0, :, :count],
                                                  arrays[i][:, record['x']:record['x'] + count])

    def test_quantization_preserves_cosines_and_norms(self):
        vectors = np.random.default_rng(42).normal(size=(8, 272)).astype(np.float32)
        encoded, norms = pack_vectors(vectors)
        decoded = np.frombuffer(base64.b64decode(encoded), dtype=np.int8).reshape(vectors.shape).astype(float)
        expected = np.dot(vectors[0], vectors[1]) / np.linalg.norm(vectors[0]) / np.linalg.norm(vectors[1])
        actual = np.dot(decoded[0], decoded[1]) / np.linalg.norm(decoded[0]) / np.linalg.norm(decoded[1])
        self.assertAlmostEqual(expected, actual, delta=.01)
        np.testing.assert_allclose(norms, np.linalg.norm(vectors, axis=1), atol=.0001)


if __name__ == '__main__':
    unittest.main()
