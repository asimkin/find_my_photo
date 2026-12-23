import json
import os
import re
import tempfile
import unittest
import urllib.parse
from datetime import datetime

import album_report


def _make_photo(source_dir, name, taken_at, **overrides):
    path = os.path.join(source_dir, name)
    with open(path, "wb") as fh:
        fh.write(b"photo:" + name.encode("utf-8"))
    photo = {
        "path": path,
        "basename": name,
        "taken_at": taken_at,
        "scene": "people",
        "caption": "Люди на празднике",
        "beauty": 8,
        "interest": 7,
        "quality": "good",
        "issues": [],
        "score": 7.55,
        "reason": "fill",
    }
    photo.update(overrides)
    return photo


def _make_meta(output_dir, **overrides):
    meta = {
        "total": 3,
        "analyzed": 2,
        "cached": 1,
        "failed": 0,
        "elapsed": 1.25,
        "tokens": {"prompt": 1000, "completion": 500},
        "cost": 0.00035,
        "warnings": [],
        "cluster_sizes": {1: 2, 2: 1},
        "time_range": ("16:41", "22:06"),
        "model": "gpt-6-luna",
        "output_dir": output_dir,
    }
    meta.update(overrides)
    return meta


class OutputTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self.source = os.path.join(self.root, "source")
        self.output = os.path.join(self.root, "album_picks")
        os.makedirs(self.source)

    def _ts(self, hour, minute=0):
        return datetime(2026, 11, 20, hour, minute, 0).timestamp()

    def test_copy_order_names_and_manifest(self):
        a = _make_photo(self.source, "a.jpg", self._ts(18))
        b = _make_photo(self.source, "b.jpg", self._ts(19))
        meta = _make_meta(self.output)
        # Передаём не по порядку — копии всё равно должны идти по времени.
        result = album_report.write_outputs(
            self.output, [b, a], [], meta
        )
        self.assertEqual(result["output_folder"], self.output)
        self.assertEqual(result["copied"], 2)
        self.assertEqual(result["manifest"], ["a.jpg", "b.jpg"])
        self.assertTrue(
            os.path.exists(os.path.join(self.output, "a.jpg"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.output, "b.jpg"))
        )
        with open(os.path.join(self.output, "a.jpg"), "rb") as fh:
            self.assertEqual(fh.read(), b"photo:a.jpg")
        with open(
            os.path.join(self.output, "album_manifest.json"),
            "r",
            encoding="utf-8",
        ) as fh:
            manifest = json.load(fh)
        self.assertEqual(manifest, ["a.jpg", "b.jpg"])
        self.assertTrue(
            os.path.exists(os.path.join(self.output, "report.md"))
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.output, "album.html"))
        )

    def test_second_run_removes_stale_from_manifest_only(self):
        a = _make_photo(self.source, "a.jpg", self._ts(18))
        b = _make_photo(self.source, "b.jpg", self._ts(19))
        c = _make_photo(self.source, "c.jpg", self._ts(20))
        meta = _make_meta(self.output)
        first = album_report.write_outputs(self.output, [a, b, c], [], meta)
        self.assertEqual(first["manifest"], ["a.jpg", "b.jpg", "c.jpg"])
        keep_path = os.path.join(self.output, "keep.txt")
        with open(keep_path, "w", encoding="utf-8") as fh:
            fh.write("не трогать")

        second = album_report.write_outputs(self.output, [a, b], [], meta)
        self.assertEqual(second["copied"], 2)
        self.assertEqual(second["manifest"], ["a.jpg", "b.jpg"])
        self.assertTrue(os.path.exists(os.path.join(self.output, "a.jpg")))
        self.assertTrue(os.path.exists(os.path.join(self.output, "b.jpg")))
        self.assertFalse(os.path.exists(os.path.join(self.output, "c.jpg")))
        self.assertTrue(os.path.exists(keep_path))

    def test_manifest_traversal_is_ignored(self):
        outside = os.path.join(self.root, "outside.txt")
        with open(outside, "w", encoding="utf-8") as fh:
            fh.write("снаружи")
        os.makedirs(self.output)
        with open(
            os.path.join(self.output, "album_manifest.json"),
            "w",
            encoding="utf-8",
        ) as fh:
            json.dump(["../outside.txt", "01_legacy.jpg", "old.jpg"], fh)
        for name in ("01_legacy.jpg", "old.jpg"):
            with open(os.path.join(self.output, name), "wb") as fh:
                fh.write(b"old")
        a = _make_photo(self.source, "a.jpg", self._ts(18))
        album_report.write_outputs(self.output, [a], [], _make_meta(self.output))
        self.assertTrue(os.path.exists(outside))
        self.assertFalse(os.path.exists(os.path.join(self.output, "old.jpg")))
        self.assertFalse(
            os.path.exists(os.path.join(self.output, "01_legacy.jpg"))
        )
        self.assertTrue(os.path.exists(os.path.join(self.output, "a.jpg")))

    def test_html_escapes_caption_and_quotes_links(self):
        photo = _make_photo(
            self.source,
            "Для соц сетей 01.jpg",
            self._ts(18),
            caption="<script>alert(1)</script>",
            reason="<b>cat-first</b>",
        )
        html = album_report.render_html(
            [photo], [], _make_meta(self.output)
        )
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        encoded = urllib.parse.quote("Для соц сетей 01.jpg")
        self.assertTrue(encoded.startswith("%D0%94"))
        self.assertTrue(encoded.endswith("%2001.jpg"))
        self.assertIn('src="' + encoded + '"', html)
        self.assertIn('loading="lazy"', html)
        self.assertIn("Оценка модели, причина — алгоритм отбора", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_report_contains_stats_and_warnings(self):
        photo = _make_photo(
            self.source,
            "a.jpg",
            self._ts(18, 30),
            scene="stage",
            caption="Сцена | зал",
            reason="cat-first:stage",
        )
        meta = _make_meta(
            self.output,
            total=5,
            analyzed=3,
            cached=2,
            failed=1,
            elapsed=12.34,
            tokens={"prompt": 1000, "completion": 500},
            cost=0.0006,
            warnings=["мало уникальных серий: 2 < 15"],
            cluster_sizes={1: 2, 3: 1},
            time_range=("16:41", "22:06"),
        )
        md = album_report.render_report_md([photo], meta)
        self.assertIn(
            "| № | файл | время | сцена | beauty | interest | подпись | причина |",
            md,
        )
        self.assertIn("a.jpg", md)
        self.assertIn("18:30", md)
        self.assertIn("stage", md)
        self.assertIn("cat-first:stage", md)
        self.assertIn("Сцена \\| зал", md)
        self.assertIn("Всего фото: 5", md)
        self.assertIn("Проанализировано моделью: 3", md)
        self.assertIn("Из кеша: 2", md)
        self.assertIn("Ошибок анализа: 1", md)
        self.assertIn("Время работы: 12.34 с", md)
        self.assertIn("Модель: gpt-6-luna", md)
        self.assertIn("16:41–22:06", md)
        self.assertIn("Токены: вход 1000, выход 500", md)
        self.assertIn("Оценка стоимости: $0.0006", md)
        self.assertIn("Распределение серий", md)
        self.assertIn("1 кадр: 2", md)
        self.assertIn("3 кадра: 1", md)
        self.assertIn("мало уникальных серий: 2 < 15", md)

    def test_reserve_copies_and_html_src(self):
        a = _make_photo(self.source, "a.jpg", self._ts(18))
        reserve_1 = _make_photo(
            self.source,
            "Для соц сетей 02.jpg",
            self._ts(19),
            caption="Запасной кадр",
            reason=None,
        )
        reserve_2 = _make_photo(self.source, "b.jpg", self._ts(20))
        result = album_report.write_outputs(
            self.output, [a], [reserve_1, reserve_2], _make_meta(self.output)
        )
        expected_manifest = [
            "a.jpg",
            "reserve/Для соц сетей 02.jpg",
            "reserve/b.jpg",
        ]
        self.assertEqual(result["manifest"], expected_manifest)
        self.assertEqual(result["copied"], 1)
        reserve_copy = os.path.join(
            self.output, "reserve", "Для соц сетей 02.jpg"
        )
        self.assertTrue(os.path.exists(reserve_copy))
        with open(reserve_copy, "rb") as fh:
            self.assertEqual(fh.read(), b"photo:" + "Для соц сетей 02.jpg".encode("utf-8"))
        with open(
            os.path.join(self.output, "album_manifest.json"),
            "r",
            encoding="utf-8",
        ) as fh:
            self.assertEqual(json.load(fh), expected_manifest)
        html = album_report.render_html(
            [a], [reserve_1, reserve_2], _make_meta(self.output)
        )
        src_1 = urllib.parse.quote("reserve/Для соц сетей 02.jpg")
        src_2 = urllib.parse.quote("reserve/b.jpg")
        self.assertIn('src="' + src_1 + '"', html)
        self.assertIn('src="' + src_2 + '"', html)
        self.assertTrue(src_1.startswith("reserve/%D0%94"))

    def test_same_basename_gets_deterministic_suffixes(self):
        dir_1 = os.path.join(self.source, "day1")
        dir_2 = os.path.join(self.source, "day2")
        os.makedirs(dir_1)
        os.makedirs(dir_2)
        first = _make_photo(dir_1, "x.jpg", self._ts(18))
        second = _make_photo(dir_2, "x.jpg", self._ts(19))
        with open(second["path"], "wb") as fh:
            fh.write(b"second")
        reserve_1 = _make_photo(dir_1, "r.jpg", self._ts(20), reason=None)
        reserve_2 = _make_photo(dir_2, "r.jpg", self._ts(21), reason=None)
        with open(reserve_2["path"], "wb") as fh:
            fh.write(b"reserve-second")
        result = album_report.write_outputs(
            self.output,
            [second, first],
            [reserve_1, reserve_2],
            _make_meta(self.output),
        )
        expected = [
            "x.jpg",
            "x_2.jpg",
            "reserve/r.jpg",
            "reserve/r_2.jpg",
        ]
        self.assertEqual(result["manifest"], expected)
        self.assertEqual(result["copied"], 2)
        with open(os.path.join(self.output, "x.jpg"), "rb") as fh:
            self.assertEqual(fh.read(), b"photo:x.jpg")
        with open(os.path.join(self.output, "x_2.jpg"), "rb") as fh:
            self.assertEqual(fh.read(), b"second")
        with open(
            os.path.join(self.output, "album_manifest.json"),
            "r",
            encoding="utf-8",
        ) as fh:
            self.assertEqual(json.load(fh), expected)
        with open(
            os.path.join(self.output, "report.md"), "r", encoding="utf-8"
        ) as fh:
            report = fh.read()
        self.assertIn("| 1 | x.jpg |", report)
        self.assertIn("| 2 | x_2.jpg |", report)
        with open(
            os.path.join(self.output, "album.html"), "r", encoding="utf-8"
        ) as fh:
            page = fh.read()
        srcs = re.findall(r'<img[^>]+src="([^"]+)"', page)
        resolved = [urllib.parse.unquote(src) for src in srcs]
        self.assertEqual(resolved, expected)
        for relative in resolved:
            full = os.path.join(self.output, *relative.split("/"))
            self.assertTrue(os.path.exists(full), relative)

    def test_case_only_basenames_get_suffixes(self):
        dir_1 = os.path.join(self.source, "day1")
        dir_2 = os.path.join(self.source, "day2")
        os.makedirs(dir_1)
        os.makedirs(dir_2)
        upper = _make_photo(dir_1, "X.jpg", self._ts(18))
        lower = _make_photo(dir_2, "x.jpg", self._ts(19))
        with open(upper["path"], "wb") as fh:
            fh.write(b"upper")
        with open(lower["path"], "wb") as fh:
            fh.write(b"lower")
        reserve_upper = _make_photo(
            dir_1, "R.JPG", self._ts(20), reason=None
        )
        reserve_lower = _make_photo(
            dir_2, "r.jpg", self._ts(21), reason=None
        )
        with open(reserve_upper["path"], "wb") as fh:
            fh.write(b"reserve-upper")
        with open(reserve_lower["path"], "wb") as fh:
            fh.write(b"reserve-lower")
        result = album_report.write_outputs(
            self.output,
            [lower, upper],
            [reserve_upper, reserve_lower],
            _make_meta(self.output),
        )
        expected = [
            "X.jpg",
            "x_2.jpg",
            "reserve/R.JPG",
            "reserve/r_2.jpg",
        ]
        self.assertEqual(result["manifest"], expected)
        self.assertEqual(result["copied"], 2)
        with open(os.path.join(self.output, "X.jpg"), "rb") as fh:
            self.assertEqual(fh.read(), b"upper")
        with open(os.path.join(self.output, "x_2.jpg"), "rb") as fh:
            self.assertEqual(fh.read(), b"lower")
        with open(
            os.path.join(self.output, "reserve", "R.JPG"), "rb"
        ) as fh:
            self.assertEqual(fh.read(), b"reserve-upper")
        with open(
            os.path.join(self.output, "reserve", "r_2.jpg"), "rb"
        ) as fh:
            self.assertEqual(fh.read(), b"reserve-lower")
        with open(
            os.path.join(self.output, "album_manifest.json"),
            "r",
            encoding="utf-8",
        ) as fh:
            self.assertEqual(json.load(fh), expected)
        with open(
            os.path.join(self.output, "report.md"), "r", encoding="utf-8"
        ) as fh:
            report = fh.read()
        self.assertIn("| 1 | X.jpg |", report)
        self.assertIn("| 2 | x_2.jpg |", report)
        with open(
            os.path.join(self.output, "album.html"), "r", encoding="utf-8"
        ) as fh:
            page = fh.read()
        srcs = re.findall(r'<img[^>]+src="([^"]+)"', page)
        resolved = [urllib.parse.unquote(src) for src in srcs]
        self.assertEqual(resolved, expected)
        for relative in resolved:
            full = os.path.join(self.output, *relative.split("/"))
            self.assertTrue(os.path.exists(full), relative)

    def test_selected_photo_named_reserve_avoids_folder_collision(self):
        reserve_named = _make_photo(
            self.source, "reserve", self._ts(18)
        )
        result = album_report.write_outputs(
            self.output, [reserve_named], [], _make_meta(self.output)
        )
        self.assertEqual(result["manifest"], ["reserve_2"])
        self.assertTrue(
            os.path.isfile(os.path.join(self.output, "reserve_2"))
        )

    def test_second_run_removes_stale_reserve_and_keeps_unrelated(self):
        a = _make_photo(self.source, "a.jpg", self._ts(18))
        r1 = _make_photo(self.source, "res1.jpg", self._ts(19))
        r2 = _make_photo(self.source, "res2.jpg", self._ts(20))
        r3 = _make_photo(self.source, "res3.jpg", self._ts(21))
        meta = _make_meta(self.output)
        first = album_report.write_outputs(self.output, [a], [r1, r2], meta)
        self.assertEqual(
            first["manifest"],
            ["a.jpg", "reserve/res1.jpg", "reserve/res2.jpg"],
        )
        keep_root = os.path.join(self.output, "keep.txt")
        keep_reserve = os.path.join(self.output, "reserve", "keep.txt")
        for path in (keep_root, keep_reserve):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("не трогать")

        second = album_report.write_outputs(self.output, [a], [r3], meta)
        self.assertEqual(
            second["manifest"], ["a.jpg", "reserve/res3.jpg"]
        )
        self.assertTrue(
            os.path.exists(os.path.join(self.output, "reserve", "res3.jpg"))
        )
        self.assertFalse(
            os.path.exists(os.path.join(self.output, "reserve", "res1.jpg"))
        )
        self.assertFalse(
            os.path.exists(os.path.join(self.output, "reserve", "res2.jpg"))
        )
        self.assertTrue(os.path.exists(keep_root))
        self.assertTrue(os.path.exists(keep_reserve))

        third = album_report.write_outputs(self.output, [a], [], meta)
        self.assertEqual(third["manifest"], ["a.jpg"])
        self.assertFalse(
            os.path.exists(os.path.join(self.output, "reserve", "res3.jpg"))
        )
        self.assertTrue(os.path.exists(keep_root))
        self.assertTrue(os.path.exists(keep_reserve))
        html = album_report.render_html([a], [], meta)
        self.assertNotIn("Запасные", html)

    def test_selected_html_srcs_exist_after_write_outputs(self):
        a = _make_photo(self.source, "a.jpg", self._ts(18))
        b = _make_photo(self.source, "Для соц сетей.jpg", self._ts(19))
        reserve = _make_photo(self.source, "r.jpg", self._ts(20))
        album_report.write_outputs(
            self.output, [a, b], [reserve], _make_meta(self.output)
        )
        with open(
            os.path.join(self.output, "album.html"), "r", encoding="utf-8"
        ) as fh:
            page = fh.read()
        srcs = re.findall(r'<img[^>]+src="([^"]+)"', page)
        resolved = [urllib.parse.unquote(src) for src in srcs]
        self.assertIn("a.jpg", resolved)
        self.assertIn("Для соц сетей.jpg", resolved)
        self.assertIn("reserve/r.jpg", resolved)
        self.assertEqual(len(resolved), 3)
        for relative in resolved:
            full = os.path.join(self.output, *relative.split("/"))
            self.assertTrue(os.path.exists(full), relative)

    def test_copy_failure_skips_photo_and_warns(self):
        a = _make_photo(self.source, "a.jpg", self._ts(18))
        missing_selected = _make_photo(self.source, "b.jpg", self._ts(19))
        c = _make_photo(self.source, "c.jpg", self._ts(20))
        os.remove(missing_selected["path"])
        reserve_ok = _make_photo(
            self.source, "r_ok.jpg", self._ts(21), reason=None
        )
        missing_reserve = _make_photo(
            self.source, "r_missing.jpg", self._ts(22), reason=None
        )
        os.remove(missing_reserve["path"])
        meta = _make_meta(self.output)
        result = album_report.write_outputs(
            self.output,
            [a, missing_selected, c],
            [reserve_ok, missing_reserve],
            meta,
        )
        self.assertEqual(result["copied"], 2)
        self.assertEqual(
            result["manifest"],
            ["a.jpg", "c.jpg", "reserve/r_ok.jpg"],
        )
        warnings = meta["warnings"]
        self.assertTrue(
            any("не удалось скопировать b.jpg" in w for w in warnings),
            warnings,
        )
        self.assertTrue(
            any("не удалось скопировать r_missing.jpg" in w for w in warnings),
            warnings,
        )
        self.assertTrue(os.path.exists(os.path.join(self.output, "a.jpg")))
        self.assertTrue(os.path.exists(os.path.join(self.output, "c.jpg")))
        self.assertFalse(os.path.exists(os.path.join(self.output, "b.jpg")))
        self.assertTrue(
            os.path.exists(
                os.path.join(self.output, "reserve", "r_ok.jpg")
            )
        )
        with open(
            os.path.join(self.output, "report.md"), "r", encoding="utf-8"
        ) as fh:
            report = fh.read()
        self.assertIn("не удалось скопировать b.jpg", report)
        self.assertNotIn("| b.jpg |", report)
        with open(
            os.path.join(self.output, "album.html"), "r", encoding="utf-8"
        ) as fh:
            page = fh.read()
        srcs = re.findall(r'<img[^>]+src="([^"]+)"', page)
        resolved = [urllib.parse.unquote(src) for src in srcs]
        self.assertEqual(
            resolved, ["a.jpg", "c.jpg", "reserve/r_ok.jpg"]
        )
        for relative in resolved:
            full = os.path.join(self.output, *relative.split("/"))
            self.assertTrue(os.path.exists(full), relative)

    def test_reserve_block_hidden_when_empty(self):
        selected = [_make_photo(self.source, "a.jpg", self._ts(18))]
        reserve = [
            _make_photo(
                self.source,
                "b.jpg",
                self._ts(19),
                caption="Запасной кадр",
                reason=None,
            )
        ]
        html_empty = album_report.render_html(
            selected, [], _make_meta(self.output)
        )
        self.assertNotIn("Запасные", html_empty)
        html_with = album_report.render_html(
            selected, reserve, _make_meta(self.output)
        )
        self.assertIn("Запасные", html_with)
        self.assertIn("Запасной кадр", html_with)


class CostTest(unittest.TestCase):
    def test_estimate_cost(self):
        self.assertAlmostEqual(
            album_report.estimate_cost("gpt-6-luna", 1000, 1000), 0.0006
        )
        self.assertIsNone(album_report.estimate_cost("other-model", 1, 1))


if __name__ == "__main__":
    unittest.main()
