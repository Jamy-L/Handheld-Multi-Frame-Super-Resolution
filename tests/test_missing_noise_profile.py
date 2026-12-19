"""Tests for DNG bursts without a NoiseProfile (0xC761) tag."""

import tempfile
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from handheld_super_resolution import utils_dng


class _FakeRaw:
    def __init__(self, image: np.ndarray) -> None:
        self.raw_image = image
        self.white_level = 4095
        self.color_desc = b"RGBG"
        self.black_level_per_channel = [256, 256, 256, 256]
        self.camera_whitebalance = [2.0, 1.0, 1.5, 1.0]
        self.raw_pattern = np.array([[0, 1], [3, 2]], dtype=np.uint8)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def close(self):
        pass


class MissingNoiseProfileTests(unittest.TestCase):
    def _load_with_tags(self, tags: dict):
        image = np.full((8, 8), 512, dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.dng", "b.dng"):
                (Path(tmp) / name).write_bytes(b"")
            with (
                mock.patch.object(
                    utils_dng.rawpy, "imread", side_effect=lambda _: _FakeRaw(image)
                ),
                mock.patch.object(
                    utils_dng.raw2rgb,
                    "get_xyz2cam_from_exif",
                    return_value=np.eye(3, dtype=np.float32),
                ),
                mock.patch.object(
                    utils_dng.raw2rgb,
                    "get_camera_to_srgb_matrix",
                    return_value=np.eye(3, dtype=np.float32),
                ),
                mock.patch.object(utils_dng.exifread, "process_file", return_value=tags),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                stack = utils_dng.load_dng_burst(tmp)
        return stack, caught

    def test_load_dng_burst_warns_when_noise_profile_missing(self):
        stack, caught = self._load_with_tags({"EXIF ISOSpeedRatings": "200"})
        self.assertIsNone(stack.alpha)
        self.assertIsNone(stack.beta)
        self.assertTrue(
            any("--noise-model.alpha" in str(w.message) for w in caught),
            f"Expected NoiseProfile warning, got {[str(w.message) for w in caught]}",
        )

    def test_load_dng_burst_still_rejects_malformed_noise_profile(self):
        bad_tag = SimpleNamespace(values=[(1e-4,)])
        with self.assertRaises(ValueError):
            self._load_with_tags(
                {
                    "EXIF ISOSpeedRatings": "200",
                    "Image Tag 0xC761": bad_tag,
                }
            )


if __name__ == "__main__":
    unittest.main()
