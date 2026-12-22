import json
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime
from unittest import mock

from PIL import Image

import album_core
import album_report
import album_vlm
from album_vlm import FatalVlmError, VlmError


SCENES = (
    "people",
    "food",
    "interior",
    "exterior",
    "stage",
    "group",
    "detail",
    "other",
)


def _make_jpeg(path, seed=0, taken_at=None, shape=(64, 48)):
    """Синтетический JPEG с уникальным узором и опциональным EXIF-временем."""
    width, height = shape
    img = Image.new("RGB", shape)
    px = img.load()
    for y in range(height):
        for x in range(width):
            r = (x * (seed + 1) + y * 3 + seed * 17) % 256
            g = (y * (seed + 3) + x * 2 + seed * 29) % 256
            b = ((x ^ y) + seed * 7) % 256
            px[x, y] = (r, g, b)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if taken_at is not None:
        exif = Image.Exif()
        exif[36867] = taken_at.strftime("%Y:%m:%d %H:%M:%S")
        img.save(path, format="JPEG", exif=exif)
    else:
        img.save(path, format="JPEG")


def _make_fake_analyzer(
    calls=None,
    fail_names=(),
    fatal_names=(),
    fatal_exception=None,
):
    fail_names = set(fail_names)
    fatal_names = set(fatal_names)

    def analyze(jpeg, path):
        if calls is not None:
            calls.append(path)
        name = os.path.basename(path)
        if name in fatal_names:
            raise fatal_exception or FatalVlmError("HTTP 401: unauthorized")
        if name in fail_names:
            raise VlmError("не удалось разобрать ответ модели")
        index = sum(ord(ch) for ch in name) % len(SCENES)
        return {
            "analysis": {
                "scene": SCENES[index],
                "caption": "Кадр " + name,
                "beauty": 8,
                "interest": 7,
                "quality": "good",
                "issues": [],
            },
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }

    return analyze


def _read_lines(path):
    with open(path, encoding="utf-8") as fh:
        return [line for line in fh.read().splitlines() if line.strip()]


class CollectTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self.photos = os.path.join(self.root, "photos")
        os.makedirs(self.photos)
        self._touch(os.path.join(self.photos, "a.jpg"))
        self._touch(os.path.join(self.photos, "sub", "b.PNG"))
        self._touch(os.path.join(self.photos, "notes.txt"))
        self._touch(os.path.join(self.photos, "find_results", "c.jpg"))
        self._touch(os.path.join(self.photos, "album_picks", "d.jpg"))
        self._touch(os.path.join(self.photos, "other_out", "e.jpg"))
        self._touch(os.path.join(self.photos, "sub", "deep", "f.jpeg"))

    def _touch(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(b"x")

    def test_excludes_output_and_find_results(self):
        output_dir = os.path.join(self.photos, "album_picks")
        photos = album_core.collect_album_photos(
            self.photos,
            exclude_dirs=[output_dir, os.path.join(self.photos, "other_out")],
        )
        expected = sorted(
            [
                os.path.join(self.photos, "a.jpg"),
                os.path.join(self.photos, "sub", "b.PNG"),
                os.path.join(self.photos, "sub", "deep", "f.jpeg"),
            ]
        )
        self.assertEqual(photos, expected)


class CacheTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self.cache_path = os.path.join(self.root, "out", "analysis.jsonl")

    def test_header_mismatch_truncates(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "_header": {
                            "model": "old-model",
                            "prompt_version": "v1",
                            "image_size": 768,
                        }
                    }
                )
                + "\n"
            )
            fh.write(json.dumps({"key": "k1", "path": "p1"}) + "\n")
        header = {
            "model": "gpt-6-luna",
            "prompt_version": album_vlm.PROMPT_VERSION,
            "image_size": 768,
        }
        self.assertEqual(album_core.load_cache(self.cache_path, header), {})
        lines = _read_lines(self.cache_path)
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["_header"], header)

    def test_missing_file_gets_header(self):
        header = {"model": "m", "prompt_version": "v1", "image_size": 512}
        self.assertEqual(album_core.load_cache(self.cache_path, header), {})
        lines = _read_lines(self.cache_path)
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0])["_header"], header)

    def test_append_and_reload(self):
        header = {"model": "m", "prompt_version": "v1", "image_size": 768}
        album_core.load_cache(self.cache_path, header)
        path = os.path.join(self.root, "a.jpg")
        key = album_core.cache_key(path, 10, 20)
        self.assertEqual(key, "%s|10|20" % os.path.abspath(path))
        entry = {
            "key": key,
            "path": path,
            "size": 10,
            "mtime_ns": 20,
            "analysis": {"beauty": 5},
            "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        }
        album_core.append_cache(self.cache_path, entry)
        updated = dict(entry, analysis={"beauty": 9})
        album_core.append_cache(self.cache_path, updated)
        other = {
            "key": album_core.cache_key(path + "2", 11, 21),
            "path": path + "2",
            "size": 11,
            "mtime_ns": 21,
            "analysis": {"beauty": 6},
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        }
        album_core.append_cache(self.cache_path, other)
        loaded = album_core.load_cache(self.cache_path, header)
        self.assertEqual(set(loaded), {key, other["key"]})
        self.assertEqual(loaded[key]["analysis"], {"beauty": 9})
        self.assertEqual(loaded[other["key"]]["path"], path + "2")
        self.assertEqual(len(_read_lines(self.cache_path)), 4)


class BuildAlbumTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self.photos = os.path.join(self.root, "photos")
        self.output = os.path.join(self.root, "album_picks")
        os.makedirs(self.photos)
        self.counter = 0

    def _add_photos(self, names, start_hour=10, step_minutes=30, exif=True):
        paths = []
        for index, name in enumerate(names):
            path = os.path.join(self.photos, name)
            minute_total = start_hour * 60 + index * step_minutes
            taken_at = datetime(
                2026, 11, 20, minute_total // 60, minute_total % 60
            )
            _make_jpeg(path, seed=index + 1, taken_at=taken_at if exif else None)
            paths.append(path)
        return paths

    def _cache_entries(self, output_dir=None):
        output_dir = output_dir or self.output
        lines = _read_lines(os.path.join(output_dir, album_core.CACHE_FILE))
        return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]

    def _run(self, **kwargs):
        return album_core.build_album(self.photos, **kwargs)

    def test_end_to_end_with_fake_analyze_fn(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg"])
        calls = []
        progress = []
        result = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=calls),
            workers=2,
            progress_callback=lambda done, total: progress.append((done, total)),
        )
        self.assertNotIn("error", result)
        self.assertEqual(result["total"], 6)
        self.assertEqual(result["analyzed"], 6)
        self.assertEqual(result["cached"], 0)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["tokens"], {"prompt": 600, "completion": 120})
        self.assertIsNotNone(result["cost"])
        self.assertGreater(result["cost"], 0)
        self.assertGreaterEqual(result["elapsed"], 0)
        self.assertEqual(len(calls), 6)
        self.assertEqual(result["output_folder"], self.output)
        self.assertEqual(result["copied"], 3)
        self.assertEqual(len(result["selected"]), 3)
        self.assertEqual(len(result["reserve"]), 3)
        self.assertEqual(result["time_range"], ("10:00", "12:30"))
        self.assertEqual(sum(result["clusters"].values()), 6)
        self.assertFalse(
            any("EXIF" in warning for warning in result["warnings"])
        )
        for photo in result["selected"]:
            self.assertEqual(
                photo["basename"], os.path.basename(photo["path"])
            )
            self.assertTrue(photo.get("reason"))
            self.assertEqual(photo["time_source"], "exif")
        for photo in result["reserve"]:
            self.assertEqual(
                photo["basename"], os.path.basename(photo["path"])
            )

        names = sorted(os.listdir(self.output))
        selected_copies = [n for n in names if n[:2].isdigit() and n[2] == "_"]
        self.assertEqual(len(selected_copies), 3)
        for index in range(1, 4):
            self.assertTrue(
                any(n.startswith("%02d_" % index) for n in selected_copies)
            )
        for expected in ("report.md", "album.html", "analysis.jsonl"):
            self.assertTrue(os.path.isfile(os.path.join(self.output, expected)))

        header, entries = self._cache_entries()
        self.assertEqual(
            header["_header"],
            {
                "model": album_core.DEFAULT_MODEL,
                "prompt_version": album_vlm.PROMPT_VERSION,
                "image_size": 768,
            },
        )
        self.assertEqual(len(entries), 6)
        for entry in entries:
            for field in ("key", "path", "size", "mtime_ns", "analysis", "usage"):
                self.assertIn(field, entry)

        self.assertEqual(progress[-1], (6, 6))
        self.assertEqual(len(progress), 6)
        self.assertEqual(sorted(done for done, _ in progress), [1, 2, 3, 4, 5, 6])
        self.assertTrue(all(total == 6 for _, total in progress))

    def test_second_run_uses_cache_no_calls(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg"])
        first_calls = []
        first = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=first_calls),
        )
        self.assertNotIn("error", first)
        self.assertEqual(len(first_calls), 4)

        second_calls = []
        second = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=second_calls),
        )
        self.assertNotIn("error", second)
        self.assertEqual(second_calls, [])
        self.assertEqual(second["cached"], 4)
        self.assertEqual(second["analyzed"], 0)
        self.assertEqual(second["failed"], 0)
        self.assertEqual(second["tokens"], {"prompt": 0, "completion": 0})
        self.assertEqual(second["cost"], 0.0)
        self.assertEqual(
            [p["basename"] for p in second["selected"]],
            [p["basename"] for p in first["selected"]],
        )
        _header, entries = self._cache_entries()
        self.assertEqual(len(entries), 4)

    def test_refresh_reanalyzes(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg"])
        calls1 = []
        self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=calls1),
        )
        self.assertEqual(len(calls1), 3)

        calls2 = []
        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=calls2),
            refresh=True,
        )
        self.assertNotIn("error", result)
        self.assertEqual(len(calls2), 3)
        self.assertEqual(result["analyzed"], 3)
        self.assertEqual(result["cached"], 0)
        _header, entries = self._cache_entries()
        self.assertEqual(len(entries), 6)

    def test_failed_photo_not_cached_and_retried(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg"])
        first_calls = []
        first = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(
                calls=first_calls, fail_names=("b.jpg",)
            ),
        )
        self.assertNotIn("error", first)
        self.assertEqual(first["failed"], 1)
        self.assertEqual(first["analyzed"], 2)
        self.assertEqual(first["cached"], 0)
        self.assertEqual(len(first_calls), 3)
        _header, entries = self._cache_entries()
        self.assertEqual(len(entries), 2)
        self.assertNotIn(
            "b.jpg", [os.path.basename(entry["path"]) for entry in entries]
        )
        self.assertEqual(
            [p["basename"] for p in first["selected"]], ["a.jpg", "c.jpg"]
        )

        second_calls = []
        second = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=second_calls),
        )
        self.assertNotIn("error", second)
        self.assertEqual(
            [os.path.basename(p) for p in second_calls], ["b.jpg"]
        )
        self.assertEqual(second["cached"], 2)
        self.assertEqual(second["analyzed"], 1)
        self.assertEqual(second["failed"], 0)
        _header, entries = self._cache_entries()
        self.assertEqual(len(entries), 3)

    def test_fatal_flushes_cache(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"])
        calls = []
        first = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(
                calls=calls, fatal_names=("c.jpg",)
            ),
            workers=1,
        )
        self.assertEqual(first["error"], "fatal")
        self.assertIn("message", first)
        _header, entries = self._cache_entries()
        self.assertEqual(
            [os.path.basename(entry["path"]) for entry in entries],
            ["a.jpg", "b.jpg"],
        )

        second_calls = []
        second = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=second_calls),
            workers=1,
        )
        self.assertNotIn("error", second)
        self.assertEqual(second["cached"], 2)
        self.assertEqual(second["analyzed"], 3)
        self.assertEqual(
            sorted(os.path.basename(p) for p in second_calls),
            ["c.jpg", "d.jpg", "e.jpg"],
        )

    def test_fatal_parallel_neighbors_cached(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg"])
        barrier = threading.Barrier(3)
        base = _make_fake_analyzer()

        def analyze(jpeg, path):
            name = os.path.basename(path)
            barrier.wait(timeout=5)
            if name == "a.jpg":
                raise FatalVlmError("HTTP 401: unauthorized")
            time.sleep(0.15 if name == "c.jpg" else 0.02)
            return base(jpeg, path)

        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=analyze,
            workers=3,
        )
        self.assertEqual(result["error"], "fatal")
        self.assertIn("401", result["message"])
        _header, entries = self._cache_entries()
        self.assertEqual(
            sorted(os.path.basename(entry["path"]) for entry in entries),
            ["b.jpg", "c.jpg"],
        )
        for entry in entries:
            self.assertEqual(
                entry["usage"],
                {"prompt_tokens": 100, "completion_tokens": 20},
            )
        second_calls = []
        second = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=second_calls),
        )
        self.assertNotIn("error", second)
        self.assertEqual(second["cached"], 2)
        self.assertEqual(second["analyzed"], 1)
        self.assertEqual(
            [os.path.basename(p) for p in second_calls], ["a.jpg"]
        )

    def test_circuit_breaker_keeps_parallel_success(self):
        names = ["%02d.jpg" % i for i in range(11)]
        self._add_photos(names)
        base = _make_fake_analyzer()

        def analyze(jpeg, path):
            name = os.path.basename(path)
            if name == "01.jpg":
                time.sleep(0.3)
                return base(jpeg, path)
            raise VlmError("ошибка анализа")

        result = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=analyze,
            workers=2,
        )
        self.assertEqual(result["error"], "too_many_failures")
        _header, entries = self._cache_entries()
        self.assertEqual(
            [os.path.basename(entry["path"]) for entry in entries],
            ["01.jpg"],
        )
        self.assertEqual(
            entries[0]["usage"],
            {"prompt_tokens": 100, "completion_tokens": 20},
        )

    def test_interrupted_parallel_neighbors_cached(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg"])
        barrier = threading.Barrier(3)
        base = _make_fake_analyzer()

        def analyze(jpeg, path):
            name = os.path.basename(path)
            barrier.wait(timeout=5)
            if name == "a.jpg":
                raise KeyboardInterrupt()
            time.sleep(0.15)
            return base(jpeg, path)

        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=analyze,
            workers=3,
        )
        self.assertEqual(result["error"], "interrupted")
        _header, entries = self._cache_entries()
        self.assertEqual(
            sorted(os.path.basename(entry["path"]) for entry in entries),
            ["b.jpg", "c.jpg"],
        )
        for entry in entries:
            self.assertEqual(
                entry["usage"],
                {"prompt_tokens": 100, "completion_tokens": 20},
            )

    def test_circuit_breaker_10_failures(self):
        names = ["%02d.jpg" % i for i in range(12)]
        self._add_photos(names)
        calls = []
        result = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(
                calls=calls, fail_names=set(names)
            ),
            workers=1,
        )
        self.assertEqual(result["error"], "too_many_failures")
        self.assertIn("message", result)
        self.assertIn(
            "Последняя ошибка: не удалось разобрать ответ модели",
            result["message"],
        )
        self.assertEqual(len(calls), 10)
        lines = _read_lines(os.path.join(self.output, album_core.CACHE_FILE))
        self.assertEqual(len(lines), 1)
        self.assertIn("_header", json.loads(lines[0]))

    def test_circuit_breaker_reports_last_error(self):
        names = ["%02d.jpg" % i for i in range(11)]
        self._add_photos(names)

        def analyze(jpeg, path):
            name = os.path.basename(path)
            raise VlmError("HTTP 400: причина %s" % name)

        result = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=analyze,
            workers=1,
        )
        self.assertEqual(result["error"], "too_many_failures")
        self.assertIn(
            "Последняя ошибка: HTTP 400: причина 09.jpg",
            result["message"],
        )
        self.assertNotIn("причина 00.jpg", result["message"])

    def test_all_analyses_failed_returns_error(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg"])
        calls = []
        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(
                calls=calls, fail_names=("a.jpg", "b.jpg", "c.jpg")
            ),
            workers=1,
        )
        self.assertEqual(result["error"], "too_many_failures")
        self.assertEqual(
            result["message"],
            "Не удалось проанализировать ни одного фото. "
            "Последняя ошибка: не удалось разобрать ответ модели",
        )
        self.assertEqual(len(calls), 3)
        self.assertFalse(
            os.path.exists(os.path.join(self.output, "album.html"))
        )

    def test_cache_write_error_warns_without_failing_photos(self):
        names = ["%02d.jpg" % i for i in range(11)]
        self._add_photos(names)
        with mock.patch.object(
            album_core, "append_cache", side_effect=OSError("disk full")
        ):
            result = self._run(
                count=3,
                output_dir=self.output,
                analyze_fn=_make_fake_analyzer(),
                workers=1,
            )
        self.assertNotIn("error", result)
        self.assertEqual(result["analyzed"], 11)
        self.assertEqual(result["cached"], 0)
        self.assertEqual(result["failed"], 0)
        self.assertEqual(result["copied"], 3)
        self.assertIn(
            "не удалось записать кеш: disk full", result["warnings"]
        )
        self.assertEqual(
            result["warnings"].count("не удалось записать кеш: disk full"), 1
        )

    def test_limit_is_stride_sample(self):
        names = ["%02d.jpg" % i for i in range(10)]
        self._add_photos(names)
        calls = []
        result = self._run(
            count=15,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(calls=calls),
            limit=3,
        )
        self.assertNotIn("error", result)
        self.assertEqual(
            sorted(os.path.basename(p) for p in calls),
            ["00.jpg", "03.jpg", "07.jpg"],
        )
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["analyzed"], 3)
        self.assertEqual(
            sorted(p["basename"] for p in result["selected"]),
            ["00.jpg", "03.jpg", "07.jpg"],
        )

    def test_missing_exif_warns_and_disables_time(self):
        paths = []
        exif_time = datetime(2026, 11, 20, 10, 0, 0)
        a_path = os.path.join(self.photos, "a.jpg")
        _make_jpeg(a_path, seed=1, taken_at=exif_time)
        paths.append(a_path)
        mtimes = []
        for index, name in enumerate(["b.jpg", "c.jpg", "d.jpg", "e.jpg"], 1):
            path = os.path.join(self.photos, name)
            _make_jpeg(path, seed=index + 1, taken_at=None)
            stamp = datetime(2026, 11, 20, 10 + index, 0, 0).timestamp()
            os.utime(path, (stamp, stamp))
            mtimes.append((path, stamp))
            paths.append(path)

        result = self._run(
            count=5,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
        )
        self.assertNotIn("error", result)
        expected_warning = (
            "у 80% фото нет EXIF-времени — штрафы по времени отключены"
        )
        self.assertIn(expected_warning, result["warnings"])
        self.assertEqual(result["time_range"], ("10:00", "14:00"))
        by_name = {
            photo["basename"]: photo for photo in result["selected"]
        }
        self.assertEqual(len(by_name), 5)
        self.assertEqual(by_name["a.jpg"]["time_source"], "exif")
        for path, stamp in mtimes:
            photo = by_name[os.path.basename(path)]
            self.assertEqual(photo["time_source"], "mtime")
            self.assertAlmostEqual(photo["taken_at"], stamp, places=3)

    def test_no_api_key_error_without_analyze_fn(self):
        self._add_photos(["a.jpg", "b.jpg"])
        with mock.patch.dict(os.environ, {"LLM_PROXY_API_KEY": ""}):
            result = self._run(count=2, output_dir=self.output)
        self.assertEqual(result["error"], "no_api_key")
        self.assertIn("message", result)

    def test_output_inside_photos_folder_not_reanalyzed(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg"])
        first_calls = []
        first = self._run(
            count=3,
            analyze_fn=_make_fake_analyzer(calls=first_calls),
        )
        self.assertNotIn("error", first)
        default_output = os.path.join(self.photos, album_core.DEFAULT_OUTPUT_NAME)
        self.assertEqual(first["output_folder"], default_output)
        self.assertEqual(first["copied"], 3)
        self.assertTrue(
            any(
                name[:2].isdigit() and name.endswith(".jpg")
                for name in os.listdir(default_output)
            )
        )

        second_calls = []
        second = self._run(
            count=3,
            analyze_fn=_make_fake_analyzer(calls=second_calls),
        )
        self.assertNotIn("error", second)
        self.assertEqual(second_calls, [])
        self.assertEqual(second["total"], 3)
        self.assertEqual(second["cached"], 3)


def _tile_names(meta):
    """Разобрать tile_metadata -> {номер: basename}."""
    result = {}
    for line in meta.splitlines():
        head, _sep, rest = line.partition(". ")
        if not _sep:
            continue
        try:
            number = int(head)
        except ValueError:
            continue
        parts = rest.split(", ", 2)
        if len(parts) < 3:
            continue
        result[number] = parts[2].split(", ", 1)[0]
    return result


class SemanticDedupTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self.photos = os.path.join(self.root, "photos")
        self.output = os.path.join(self.root, "album_picks")
        os.makedirs(self.photos)
        self.counter = 0

    def _add_photos(self, names, start_hour=10, step_minutes=30):
        for index, name in enumerate(names):
            path = os.path.join(self.photos, name)
            minute_total = start_hour * 60 + index * step_minutes
            taken_at = datetime(
                2026, 11, 20, minute_total // 60, minute_total % 60
            )
            _make_jpeg(path, seed=index + 1, taken_at=taken_at)

    def _run(self, **kwargs):
        return album_core.build_album(self.photos, **kwargs)

    def test_duplicate_suppressed_replacement_and_warning(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg"])
        metas = []
        jpeg_sets = []

        def review(jpegs, meta):
            self.assertIsInstance(jpegs, list)
            self.assertTrue(all(isinstance(item, bytes) for item in jpegs))
            self.assertEqual(len(jpegs), len(meta.splitlines()))
            metas.append(meta)
            jpeg_sets.append(jpegs)
            if len(metas) == 1:
                return {
                    "groups": [{"indices": [1, 2], "reason": "один человек"}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 5},
                }
            return {
                "groups": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }

        result = self._run(
            count=3,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            review_fn=review,
            workers=1,
        )
        self.assertNotIn("error", result)
        self.assertEqual(len(metas), 2)
        self.assertEqual(len(jpeg_sets[0]), len(_tile_names(metas[0])))
        self.assertGreaterEqual(len(jpeg_sets[0]), 2)
        first_names = _tile_names(metas[0])
        suppressed = first_names[1]
        kept = first_names[2]
        selected_names = [p["basename"] for p in result["selected"]]
        self.assertEqual(len(selected_names), 3)
        self.assertIn(kept, selected_names)
        self.assertNotIn(suppressed, selected_names)
        self.assertIn(
            "семантический дубль: оставлен %s вместо %s "
            "(один человек)" % (kept, suppressed),
            result["warnings"],
        )
        self.assertEqual(len(result["semantic_groups"]), 1)
        self.assertEqual(
            [g["kept"] for g in result["semantic_groups"]],
            [os.path.join(self.photos, kept)],
        )

    def test_review_cache_reused_and_refresh_requeries(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg"])

        def empty_review(jpegs, meta):
            self.assertIsInstance(jpegs, list)
            self.assertEqual(len(jpegs), len(meta.splitlines()))
            self.assertTrue(all(isinstance(item, bytes) for item in jpegs))
            return {
                "groups": [],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3},
            }

        first = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            review_fn=empty_review,
            workers=1,
        )
        self.assertNotIn("error", first)
        cache_path = os.path.join(self.output, "dedup_review.json")
        self.assertTrue(os.path.isfile(cache_path))
        with open(cache_path, encoding="utf-8") as fh:
            cached = json.load(fh)
        self.assertIn("signatures", cached)
        self.assertEqual(len(cached["signatures"]), 1)

        calls = []

        def counting_review(jpegs, meta):
            self.assertIsInstance(jpegs, list)
            calls.append(meta)
            return {
                "groups": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            }

        second = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            review_fn=counting_review,
            workers=1,
        )
        self.assertNotIn("error", second)
        self.assertEqual(calls, [])
        self.assertEqual(
            [p["basename"] for p in second["selected"]],
            [p["basename"] for p in first["selected"]],
        )
        self.assertEqual(second["tokens"], {"prompt": 0, "completion": 0})

        third = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            review_fn=counting_review,
            workers=1,
            refresh=True,
        )
        self.assertNotIn("error", third)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            third["tokens"],
            {"prompt": 4 * 100 + 100, "completion": 4 * 20 + 50},
        )

    def test_vlm_error_warns_and_keeps_series_selection(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg"])
        calls = []

        def failing_review(jpegs, meta):
            self.assertIsInstance(jpegs, list)
            calls.append(meta)
            raise VlmError("модель недоступна")

        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            review_fn=failing_review,
            workers=1,
        )
        self.assertNotIn("error", result)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(result["selected"]), 2)
        self.assertIn(
            "семантическое ревью недоступно: модель недоступна",
            result["warnings"],
        )
        self.assertEqual(result["semantic_groups"], [])

    def test_fatal_vlm_error_returns_fatal_and_keeps_analysis_cache(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg"])

        def fatal_review(jpegs, meta):
            self.assertIsInstance(jpegs, list)
            raise FatalVlmError("HTTP 401: unauthorized")

        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            review_fn=fatal_review,
            workers=1,
        )
        self.assertEqual(result["error"], "fatal")
        self.assertIn("401", result["message"])
        _header, entries = self._cache_entries()
        self.assertEqual(len(entries), 4)

    def _cache_entries(self):
        lines = _read_lines(os.path.join(self.output, album_core.CACHE_FILE))
        return json.loads(lines[0]), [json.loads(line) for line in lines[1:]]

    def test_review_usage_added_to_tokens_and_cost(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg"])

        def review(jpegs, meta):
            self.assertIsInstance(jpegs, list)
            return {
                "groups": [],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 200},
            }

        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            review_fn=review,
            workers=1,
        )
        self.assertNotIn("error", result)
        prompt = 4 * 100 + 1000
        completion = 4 * 20 + 200
        self.assertEqual(
            result["tokens"], {"prompt": prompt, "completion": completion}
        )
        self.assertAlmostEqual(
            result["cost"], album_report.estimate_cost(
                album_core.DEFAULT_MODEL, prompt, completion
            )
        )

    def test_max_review_passes_bounds_always_duplicate_review(self):
        self._add_photos(
            ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg", "f.jpg"]
        )
        calls = []

        def always_dup(jpegs, meta):
            self.assertIsInstance(jpegs, list)
            calls.append(meta)
            return {
                "groups": [{"indices": [1, 2], "reason": "дубль"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            }

        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            review_fn=always_dup,
            max_review_passes=2,
            workers=1,
        )
        self.assertNotIn("error", result)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(result["selected"]), 2)
        self.assertEqual(
            sum(
                1
                for w in result["warnings"]
                if w.startswith("семантический дубль:")
            ),
            2,
        )

    def test_custom_analyze_without_review_disables_semantics(self):
        self._add_photos(["a.jpg", "b.jpg", "c.jpg", "d.jpg"])
        result = self._run(
            count=2,
            output_dir=self.output,
            analyze_fn=_make_fake_analyzer(),
            workers=1,
        )
        self.assertNotIn("error", result)
        self.assertEqual(result["semantic_groups"], [])
        self.assertFalse(
            os.path.exists(os.path.join(self.output, "dedup_review.json"))
        )
        self.assertFalse(
            any(
                w.startswith("семантический дубль")
                or w.startswith("семантическое ревью")
                for w in result["warnings"]
            )
        )


if __name__ == "__main__":
    unittest.main()
