import contextlib
import io
import os
import tempfile
import unittest

from PIL import Image

import compress_cli
try:
    from .compress_helpers import make_noise_jpeg as _make_noise_jpeg
except ImportError:
    from compress_helpers import make_noise_jpeg as _make_noise_jpeg


class CompressCliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _run_main(self, argv):
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out):
            with contextlib.redirect_stderr(err):
                code = compress_cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_end_to_end_compresses_folder(self):
        folder = os.path.join(self.tmp.name, "picks")
        os.makedirs(folder)
        path = os.path.join(folder, "a.jpg")
        _make_noise_jpeg(path)
        limit = int(0.4 * 1024 * 1024)
        self.assertGreater(os.path.getsize(path), limit)

        code, stdout, _stderr = self._run_main([folder, "--max-size-mb", "0.4"])

        self.assertEqual(code, 0, stdout)
        self.assertLessEqual(os.path.getsize(path), limit)
        self.assertIn("Сжато: 1", stdout)
        self.assertIn("Пропущено: 0", stdout)
        self.assertIn("Ошибок: 0", stdout)

    def test_missing_folder_returns_error_code(self):
        code, stdout, _stderr = self._run_main(
            [os.path.join(self.tmp.name, "missing"), "--max-size-mb", "5"]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("не найдена", stdout)

    def test_rejects_non_positive_size(self):
        folder = os.path.join(self.tmp.name, "picks")
        os.makedirs(folder)
        code, _stdout, stderr = self._run_main([folder, "--max-size-mb", "0"])
        self.assertNotEqual(code, 0)
        self.assertTrue(stderr)

    def test_returns_error_code_when_some_files_failed(self):
        folder = os.path.join(self.tmp.name, "picks")
        os.makedirs(folder)
        good = os.path.join(folder, "good.jpg")
        _make_noise_jpeg(good)
        broken = os.path.join(folder, "broken.jpg")
        with open(broken, "wb") as f:
            f.write(b"garbage" * 100_000)

        code, stdout, _stderr = self._run_main([folder, "--max-size-mb", "0.4"])

        self.assertEqual(code, 1, stdout)
        self.assertIn("Ошибок: 1", stdout)
        self.assertLessEqual(os.path.getsize(good), int(0.4 * 1024 * 1024))


if __name__ == "__main__":
    unittest.main()
