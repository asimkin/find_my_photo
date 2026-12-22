import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from datetime import datetime

from PIL import Image

import album_semantic as S


def _make_jpeg(path, size=(64, 48), color=(120, 160, 200)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img = Image.new("RGB", size, color)
    img.save(path, format="JPEG")


def _photo(name, **extra):
    data = {"path": name}
    data.update(extra)
    return data


class BuildReviewImagesTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def _paths(self, count, size=(64, 48)):
        paths = []
        for index in range(count):
            path = os.path.join(self.root, "img_%02d.jpg" % index)
            color = (220, 20, 20) if index % 2 == 0 else (20, 20, 220)
            _make_jpeg(path, size=size, color=color)
            paths.append(path)
        return paths

    def test_single_photo_returns_jpeg_list(self):
        photos = [{"path": p} for p in self._paths(1)]
        images = S.build_review_images(photos)
        self.assertIsInstance(images, list)
        self.assertEqual(len(images), 1)
        self.assertIsInstance(images[0], bytes)
        self.assertTrue(images[0].startswith(b"\xff\xd8"))
        with Image.open(io.BytesIO(images[0])) as out:
            self.assertEqual(out.format, "JPEG")

    def test_seven_photos_preserve_order(self):
        photos = [{"path": p} for p in self._paths(7)]
        images = S.build_review_images(photos)
        self.assertEqual(len(images), 7)
        for index, data in enumerate(images):
            self.assertIsInstance(data, bytes)
            self.assertTrue(data.startswith(b"\xff\xd8"))
            with Image.open(io.BytesIO(data)) as out:
                self.assertEqual(out.format, "JPEG")
                rgb = out.convert("RGB").getpixel((5, 5))
            if index % 2 == 0:
                self.assertGreater(rgb[0], rgb[2])
            else:
                self.assertGreater(rgb[2], rgb[0])

    def test_default_image_size_limits_long_side(self):
        paths = self._paths(2, size=(1200, 900))
        photos = [{"path": p} for p in paths]
        images = S.build_review_images(photos)
        for data in images:
            with Image.open(io.BytesIO(data)) as out:
                self.assertEqual(max(out.size), S.REVIEW_IMAGE_SIZE)
        custom = S.build_review_images(photos, image_size=320)
        for data in custom:
            with Image.open(io.BytesIO(data)) as out:
                self.assertEqual(max(out.size), 320)

    def test_missing_file_raises_oserror(self):
        photos = [{"path": os.path.join(self.root, "missing.jpg")}]
        with self.assertRaises(OSError):
            S.build_review_images(photos)


class TileMetadataTest(unittest.TestCase):
    def test_format_with_time_and_caption(self):
        stamp = datetime(2026, 11, 20, 18, 28, 0).timestamp()
        photos = [
            {
                "path": "/tmp/photos/фото_1.jpg",
                "taken_at": stamp,
                "scene": "people",
                "caption": "Люди в зале",
                "beauty": 8,
                "interest": 7,
            },
            {
                "path": "/tmp/photos/b.jpg",
                "taken_at": None,
                "scene": "stage",
                "caption": "",
                "beauty": 5,
                "interest": 6,
            },
        ]
        meta = S.tile_metadata(photos)
        lines = meta.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(
            lines[0],
            "1. 18:28, people, фото_1.jpg, «Люди в зале» (b=8, i=7)",
        )
        self.assertEqual(
            lines[1],
            "2. --:--, stage, b.jpg, «» (b=5, i=6)",
        )

    def test_missing_fields_defaults(self):
        meta = S.tile_metadata([{"path": "/a/c.jpg"}])
        self.assertEqual(
            meta,
            "1. --:--, other, c.jpg, «» (b=0, i=0)",
        )

    def test_newlines_in_caption_and_scene_sanitized(self):
        stamp = datetime(2026, 11, 20, 18, 28, 0).timestamp()
        photos = [
            {
                "path": "/tmp/photos/a.jpg",
                "taken_at": stamp,
                "scene": "people\nstage",
                "caption": "Люди\nв зале\r\nутром",
                "beauty": 8,
                "interest": 7,
            }
        ]
        meta = S.tile_metadata(photos)
        self.assertEqual(len(meta.splitlines()), 1)
        self.assertEqual(
            meta,
            "1. 18:28, people stage, a.jpg, «Люди в зале  утром» (b=8, i=7)",
        )


class ReviewSignatureTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        self.path = os.path.join(self.root, "a.jpg")
        _make_jpeg(self.path)
        self.photos = [
            {
                "path": self.path,
                "score": 1.0,
                "caption": "текст",
            }
        ]

    def test_deterministic_and_sha256(self):
        sig1 = S.review_signature(self.photos, "m1", "v1")
        sig2 = S.review_signature(self.photos, "m1", "v1")
        self.assertEqual(sig1, sig2)
        self.assertEqual(len(sig1), 64)
        int(sig1, 16)

    def test_ignores_extra_fields(self):
        other = [{"path": self.path, "extra": "x", "score": 9.9}]
        self.assertEqual(
            S.review_signature(self.photos, "m1", "v1"),
            S.review_signature(other, "m1", "v1"),
        )

    def test_changes_with_model_prompt_version_image_size_and_file(self):
        base = S.review_signature(self.photos, "m1", "v1")
        self.assertNotEqual(base, S.review_signature(self.photos, "m2", "v1"))
        self.assertNotEqual(base, S.review_signature(self.photos, "m1", "v2"))
        self.assertNotEqual(
            base, S.review_signature(self.photos, "m1", "v1", image_size=512)
        )
        self.assertEqual(
            base,
            S.review_signature(
                self.photos,
                "m1",
                "v1",
                image_size=S.REVIEW_IMAGE_SIZE,
            ),
        )

        _make_jpeg(self.path, color=(10, 20, 30))
        self.assertNotEqual(base, S.review_signature(self.photos, "m1", "v1"))

    def test_missing_file_still_deterministic(self):
        missing = [{"path": os.path.join(self.root, "nope.jpg")}]
        sig1 = S.review_signature(missing, "m", "v1")
        sig2 = S.review_signature(missing, "m", "v1")
        self.assertEqual(sig1, sig2)
        self.assertNotEqual(
            sig1, S.review_signature(self.photos, "m", "v1")
        )


class ResolveDuplicateGroupsTest(unittest.TestCase):
    def test_simple_group_best_by_score(self):
        photos = [
            _photo("a.jpg", score=5.0, taken_at=10.0),
            _photo("b.jpg", score=8.0, taken_at=10.0),
            _photo("c.jpg", score=7.0, taken_at=99.0),
        ]
        groups = [{"indices": [1, 2, 3], "reason": "один стол"}]
        res = S.resolve_duplicate_groups(photos, groups)
        self.assertEqual(res["kept"], ["b.jpg"])
        self.assertEqual(res["suppressed"], ["a.jpg", "c.jpg"])
        self.assertEqual(
            res["groups"],
            [
                {
                    "kept": "b.jpg",
                    "suppressed": ["a.jpg", "c.jpg"],
                    "reason": "один стол",
                }
            ],
        )

    def test_tie_score_prefers_later_taken_at(self):
        photos = [
            _photo("a.jpg", score=7.55, taken_at=20.0),
            _photo("b.jpg", score=7.55, taken_at=21.0),
        ]
        res = S.resolve_duplicate_groups(
            photos, [{"indices": [1, 2], "reason": "r"}]
        )
        self.assertEqual(res["kept"], ["b.jpg"])
        self.assertEqual(res["suppressed"], ["a.jpg"])

    def test_tie_score_and_time_prefers_path(self):
        photos = [
            _photo("a.jpg", score=7.0, taken_at=10.0),
            _photo("b.jpg", score=7.0, taken_at=10.0),
        ]
        res = S.resolve_duplicate_groups(
            photos, [{"indices": [1, 2], "reason": "r"}]
        )
        self.assertEqual(res["kept"], ["b.jpg"])
        self.assertEqual(res["suppressed"], ["a.jpg"])

    def test_defaults_for_missing_score_and_time(self):
        photos = [_photo("a.jpg"), _photo("b.jpg", score=1.0)]
        res = S.resolve_duplicate_groups(
            photos, [{"indices": [1, 2], "reason": ""}]
        )
        self.assertEqual(res["kept"], ["b.jpg"])
        self.assertEqual(res["suppressed"], ["a.jpg"])

    def test_overlapping_groups_merge_and_reasons_join(self):
        photos = [
            _photo("a.jpg", score=1.0),
            _photo("b.jpg", score=2.0),
            _photo("c.jpg", score=3.0),
            _photo("d.jpg", score=4.0),
        ]
        groups = [
            {"indices": [1, 2], "reason": "один человек"},
            {"indices": [2, 3], "reason": "та же сцена"},
            {"indices": [1, 2], "reason": "один человек"},
        ]
        res = S.resolve_duplicate_groups(photos, groups)
        self.assertEqual(res["suppressed"], ["a.jpg", "b.jpg"])
        self.assertEqual(res["kept"], ["c.jpg"])
        self.assertEqual(len(res["groups"]), 1)
        self.assertEqual(
            res["groups"][0]["reason"], "один человек; та же сцена"
        )

    def test_invalid_indices_and_single_groups_ignored(self):
        photos = [_photo("a.jpg", score=1.0), _photo("b.jpg", score=2.0)]
        groups = [
            {"indices": [1], "reason": "x"},
            {"indices": [1, 1], "reason": "x"},
            {"indices": [1, 3], "reason": "x"},
            {"indices": [0, 1], "reason": "x"},
            {"indices": ["1", 2], "reason": "x"},
            {"indices": [1, 2.0], "reason": "x"},
            {"indices": [1, True], "reason": "x"},
        ]
        res = S.resolve_duplicate_groups(photos, groups)
        self.assertEqual(res, {"suppressed": [], "kept": [], "groups": []})

    def test_indices_deduplicated_and_bool_ignored(self):
        photos = [_photo("a.jpg", score=1.0), _photo("b.jpg", score=2.0)]
        res = S.resolve_duplicate_groups(
            photos, [{"indices": [2, 2, True, 1], "reason": "r"}]
        )
        self.assertEqual(res["kept"], ["b.jpg"])
        self.assertEqual(res["suppressed"], ["a.jpg"])

    def test_order_by_min_tile_and_suppressed_by_tile(self):
        photos = [
            _photo("p0.jpg", score=1.0),
            _photo("p1.jpg", score=5.0),
            _photo("p2.jpg", score=1.0),
            _photo("p3.jpg", score=1.0),
            _photo("p4.jpg", score=5.0),
            _photo("p5.jpg", score=1.0),
        ]
        groups = [
            {"indices": [5, 4, 6], "reason": "вторая"},
            {"indices": [1, 2, 3], "reason": "первая"},
        ]
        res = S.resolve_duplicate_groups(photos, groups)
        self.assertEqual(res["groups"][0]["kept"], "p1.jpg")
        self.assertEqual(res["groups"][0]["suppressed"], ["p0.jpg", "p2.jpg"])
        self.assertEqual(res["groups"][1]["kept"], "p4.jpg")
        self.assertEqual(res["groups"][1]["suppressed"], ["p3.jpg", "p5.jpg"])
        self.assertEqual(res["suppressed"], ["p0.jpg", "p2.jpg", "p3.jpg", "p5.jpg"])
        self.assertEqual(res["kept"], ["p1.jpg", "p4.jpg"])

    def test_empty_groups(self):
        photos = [_photo("a.jpg"), _photo("b.jpg")]
        res = S.resolve_duplicate_groups(photos, [])
        self.assertEqual(res, {"suppressed": [], "kept": [], "groups": []})

    def test_inputs_not_mutated(self):
        photos = [
            _photo("a.jpg", score=1.0, taken_at=5.0, scene="people"),
            _photo("b.jpg", score=2.0, taken_at=6.0, scene="people"),
        ]
        groups = [{"indices": [2, 1], "reason": "r", "best": 1}]
        photos_copy = copy.deepcopy(photos)
        groups_copy = copy.deepcopy(groups)
        S.resolve_duplicate_groups(photos, groups)
        self.assertEqual(photos, photos_copy)
        self.assertEqual(groups, groups_copy)

    def test_empty_reason_ignored_in_merge(self):
        photos = [
            _photo("a.jpg", score=1.0),
            _photo("b.jpg", score=2.0),
            _photo("c.jpg", score=3.0),
        ]
        groups = [
            {"indices": [1, 2], "reason": ""},
            {"indices": [2, 3], "reason": "дубль"},
        ]
        res = S.resolve_duplicate_groups(photos, groups)
        self.assertEqual(res["groups"][0]["reason"], "дубль")
        self.assertEqual(res["kept"], ["c.jpg"])


if __name__ == "__main__":
    unittest.main()
