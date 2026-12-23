import os
import tempfile
import unittest

from PIL import Image

import compress_core

try:
    from .compress_helpers import make_noise_jpeg as _make_noise_jpeg
except ImportError:
    from compress_helpers import make_noise_jpeg as _make_noise_jpeg


class CompressJpegTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_compresses_large_photo_to_target_keeping_dimensions(self):
        path = self._path("big.jpg")
        _make_noise_jpeg(path)
        old_size = os.path.getsize(path)
        target = 400_000
        self.assertGreater(old_size, target)

        result = compress_core.compress_jpeg(path, target)

        self.assertFalse(result["skipped"])
        new_size = os.path.getsize(path)
        self.assertLessEqual(new_size, target)
        self.assertLess(new_size, old_size)
        self.assertEqual(result["new_size"], new_size)
        self.assertEqual(result["old_size"], old_size)
        with Image.open(path) as img:
            self.assertEqual(img.size, (800, 600))
        self.assertGreaterEqual(result["quality"], compress_core.DEFAULT_MIN_QUALITY)
        self.assertLessEqual(result["quality"], compress_core.DEFAULT_MAX_QUALITY)
        self.assertEqual(result["scale"], 1.0)

    def test_skips_file_already_within_target(self):
        path = self._path("small.jpg")
        _make_noise_jpeg(path, shape=(32, 24), quality=60)
        with open(path, "rb") as f:
            before = f.read()

        result = compress_core.compress_jpeg(path, 10_000_000)

        self.assertTrue(result["skipped"])
        self.assertEqual(result["old_size"], len(before))
        self.assertEqual(result["new_size"], len(before))
        with open(path, "rb") as f:
            self.assertEqual(f.read(), before)

    def test_preserves_exif_datetime_original(self):
        path = self._path("exif.jpg")
        exif = Image.Exif()
        exif[36867] = "2026:12:11 20:15:00"
        exif[36868] = "2026:12:11 20:15:00"
        icc = b"FAKE_ICC_PROFILE_FOR_TEST" * 8
        img = Image.frombytes("RGB", (800, 600), os.urandom(800 * 600 * 3))
        img.save(path, format="JPEG", quality=95, exif=exif, icc_profile=icc)
        self.assertGreater(os.path.getsize(path), 400_000)

        compress_core.compress_jpeg(path, 400_000)

        with Image.open(path) as result_img:
            saved = result_img.getexif()
            self.assertEqual(saved.get(36867), "2026:12:11 20:15:00")
            self.assertEqual(saved.get(36868), "2026:12:11 20:15:00")
            self.assertEqual(result_img.info.get("icc_profile"), icc)

    def test_converts_non_rgb_file_to_jpeg(self):
        path = self._path("rgba_named.jpg")
        img = Image.frombytes("RGBA", (800, 600), os.urandom(800 * 600 * 4))
        img.save(path, format="PNG")
        old_size = os.path.getsize(path)
        target = 400_000
        self.assertGreater(old_size, target)

        result = compress_core.compress_jpeg(path, target)

        self.assertFalse(result["skipped"])
        self.assertLessEqual(os.path.getsize(path), target)
        with Image.open(path) as saved:
            self.assertEqual(saved.format, "JPEG")
            self.assertEqual(saved.mode, "RGB")

    def test_downscales_when_quality_floor_is_not_enough(self):
        path = self._path("huge.jpg")
        _make_noise_jpeg(path)
        target = 50_000

        result = compress_core.compress_jpeg(
            path, target, min_quality=90, max_quality=93
        )

        self.assertLessEqual(os.path.getsize(path), target)
        self.assertLess(result["scale"], 1.0)
        with Image.open(path) as img:
            self.assertLess(img.size[0], 800)
            self.assertLess(img.size[1], 600)

    def test_corrupt_file_raises_compress_error(self):
        path = self._path("broken.jpg")
        with open(path, "wb") as f:
            f.write(b"not a jpeg at all" * 100)

        with self.assertRaises(compress_core.CompressError):
            compress_core.compress_jpeg(path, 1000)


class CompressFolderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_compresses_recursively_and_reports_counts(self):
        folder = os.path.join(self.tmp.name, "album")
        reserve = os.path.join(folder, "reserve")
        os.makedirs(reserve)
        main_photo = os.path.join(folder, "one.jpg")
        reserve_photo = os.path.join(reserve, "two.jpg")
        _make_noise_jpeg(main_photo)
        _make_noise_jpeg(reserve_photo)
        with open(os.path.join(folder, "notes.txt"), "w") as f:
            f.write("not a photo")
        before = os.path.getsize(main_photo) + os.path.getsize(reserve_photo)

        result = compress_core.compress_folder(folder, max_size_mb=0.4)

        self.assertEqual(result["compressed"], 2)
        self.assertEqual(result["skipped"], 0)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["total_before"], before)
        self.assertEqual(result["total_after"], os.path.getsize(main_photo) + os.path.getsize(reserve_photo))
        limit = int(0.4 * compress_core.BYTES_PER_MB)
        self.assertLessEqual(os.path.getsize(main_photo), limit)
        self.assertLessEqual(os.path.getsize(reserve_photo), limit)

    def test_corrupt_file_does_not_stop_folder_and_is_reported(self):
        folder = os.path.join(self.tmp.name, "album")
        os.makedirs(folder)
        good = os.path.join(folder, "good.jpg")
        _make_noise_jpeg(good)
        broken = os.path.join(folder, "broken.jpg")
        with open(broken, "wb") as f:
            f.write(b"garbage" * 100_000)
        with open(broken, "rb") as f:
            broken_before = f.read()

        result = compress_core.compress_folder(folder, max_size_mb=0.4)

        self.assertEqual(result["compressed"], 1)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(len(result["errors"]), 1)
        self.assertIn("broken.jpg", result["errors"][0]["path"])
        with open(broken, "rb") as f:
            self.assertEqual(f.read(), broken_before)
        self.assertLessEqual(os.path.getsize(good), int(0.4 * compress_core.BYTES_PER_MB))

    def test_missing_folder_raises_compress_error(self):
        with self.assertRaises(compress_core.CompressError):
            compress_core.compress_folder(os.path.join(self.tmp.name, "nope"), 5)


if __name__ == "__main__":
    unittest.main()
