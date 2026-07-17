import unittest

import numpy as np

from emotion_detection.preprocessing import preprocess_face


class PreprocessingTests(unittest.TestCase):
    def test_face_batch_matches_training_scale(self) -> None:
        face = np.full((24, 24, 3), 255, dtype=np.uint8)

        batch = preprocess_face(face)

        self.assertEqual(batch.shape, (1, 48, 48, 1))
        self.assertEqual(batch.dtype, np.float32)
        self.assertEqual(float(batch.max()), 255.0)

    def test_empty_face_is_rejected(self) -> None:
        face = np.empty((0, 0, 3), dtype=np.uint8)

        with self.assertRaises(ValueError):
            preprocess_face(face)


if __name__ == "__main__":
    unittest.main()
