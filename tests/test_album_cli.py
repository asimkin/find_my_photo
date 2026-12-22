import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from PIL import Image

import album_cli


ANALYSIS_REPLY = {
    "scene": "people",
    "caption": "Люди в зале",
    "beauty": 8,
    "interest": 7,
    "quality": "good",
    "issues": [],
}

REVIEW_REPLY = {"duplicate_groups": []}


def _make_jpeg(path, seed=0, taken_at=None, shape=(64, 48)):
    """Синтетический JPEG с уникальным узором и опциональным EXIF-временем."""
    width, height = shape
    img = Image.new("RGB", shape)
    px = img.load()
    for y in range(height):
        for x in range(width):
            r = (x * (seed + 5) + y * 7 + seed * 31) % 256
            g = (y * (seed + 11) + x * 3 + seed * 13) % 256
            b = ((x * 2 ^ y * 5) + seed * 23) % 256
            px[x, y] = (r, g, b)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if taken_at is not None:
        exif = Image.Exif()
        exif[36867] = taken_at.strftime("%Y:%m:%d %H:%M:%S")
        img.save(path, format="JPEG", exif=exif)
    else:
        img.save(path, format="JPEG")


class _FakeHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8", "replace")
        reply = REVIEW_REPLY if "duplicate_groups" in raw else ANALYSIS_REPLY
        payload = {
            "choices": [
                {"message": {"content": json.dumps(reply, ensure_ascii=False)}}
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


class CliIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.base_url = "http://127.0.0.1:%d/v1" % self.server.server_address[1]

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _run_main(self, argv, env=None):
        out = io.StringIO()
        err = io.StringIO()
        with mock.patch.dict(os.environ, env or {}, clear=False):
            with contextlib.redirect_stdout(out):
                with contextlib.redirect_stderr(err):
                    code = album_cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_end_to_end_against_fake_server(self):
        folder = os.path.join(self.tmp.name, "photos")
        out = os.path.join(self.tmp.name, "picks")
        times = [
            datetime(2026, 11, 20, 16, 40, 0),
            datetime(2026, 11, 20, 17, 20, 0),
            datetime(2026, 11, 20, 18, 5, 0),
            datetime(2026, 11, 20, 19, 50, 0),
        ]
        for index, taken_at in enumerate(times):
            _make_jpeg(
                os.path.join(folder, "img_%02d.jpg" % (index + 1)),
                seed=index,
                taken_at=taken_at,
            )

        env = {
            "LLM_PROXY_API_KEY": "test-key",
            "LLM_PROXY_BASE_URL": self.base_url,
        }
        code, stdout, _stderr = self._run_main(
            [folder, "-o", out, "-n", "2", "-w", "1"], env=env
        )
        self.assertEqual(code, 0, stdout)
        entries = sorted(os.listdir(out))
        first = [name for name in entries if name.startswith("01_")]
        second = [name for name in entries if name.startswith("02_")]
        self.assertEqual(len(first), 1, entries)
        self.assertEqual(len(second), 1, entries)
        self.assertTrue(first[0].endswith(".jpg"))
        self.assertTrue(second[0].endswith(".jpg"))
        for name in ("report.md", "album.html", "analysis.jsonl"):
            self.assertTrue(os.path.exists(os.path.join(out, name)), name)
        self.assertNotIn("test-key", stdout)
        self.assertIn("2", stdout)
        self.assertIn(out, stdout)

    def test_missing_api_key_message(self):
        folder = os.path.join(self.tmp.name, "one_photo")
        _make_jpeg(
            os.path.join(folder, "img_01.jpg"),
            seed=1,
            taken_at=datetime(2026, 11, 20, 16, 40, 0),
        )
        out = os.path.join(self.tmp.name, "picks_missing_key")
        env = {"LLM_PROXY_API_KEY": ""}
        code, stdout, _stderr = self._run_main(
            [folder, "-o", out], env=env
        )
        self.assertEqual(code, 1)
        self.assertIn("LLM_PROXY_API_KEY", stdout)
        self.assertIn("secret exec -- ./run_album.sh", stdout)

    def test_missing_folder_returns_error(self):
        missing = os.path.join(self.tmp.name, "does_not_exist")
        code, stdout, _stderr = self._run_main([missing])
        self.assertEqual(code, 1)
        self.assertIn(missing, stdout)

    def test_missing_photos_without_tty_returns_2(self):
        fake_stdin = io.StringIO()
        with mock.patch("sys.stdin", fake_stdin):
            code, stdout, _stderr = self._run_main([])
        self.assertEqual(code, 2)
        self.assertIn("Укажи папку с фотографиями", stdout)

    def test_tty_prompt_eof_returns_2(self):
        class _TtyStdin(io.StringIO):
            def isatty(self):
                return True

        with mock.patch("sys.stdin", _TtyStdin()):
            with mock.patch("builtins.input", side_effect=EOFError):
                code, stdout, _stderr = self._run_main([])
        self.assertEqual(code, 2)
        self.assertIn("Ввод прерван", stdout)

    def test_invalid_count_returns_2(self):
        folder = os.path.join(self.tmp.name, "any")
        code, _stdout, _stderr = self._run_main([folder, "-n", "0"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
