import copy
import unittest

from PIL import Image

import album_select as S


def _stripes(invert=False):
    vals = [0, 255, 0, 255, 0, 255, 0, 255, 0]
    if invert:
        vals = [255 - v for v in vals]
    img = Image.new("L", (9, 8))
    px = img.load()
    for y in range(8):
        for x in range(9):
            px[x, y] = vals[x]
    return img


class ScoreTest(unittest.TestCase):
    def test_formula_and_penalties(self):
        base = {"beauty": 8, "interest": 6, "quality": "good", "issues": []}
        self.assertAlmostEqual(S.score_photo(base), 0.55 * 8 + 0.45 * 6)
        self.assertAlmostEqual(
            S.score_photo({**base, "quality": "bad"}), 0.55 * 8 + 0.45 * 6 - 4
        )
        self.assertAlmostEqual(
            S.score_photo({**base, "issues": ["blur", "noise", "nope"]}),
            0.55 * 8 + 0.45 * 6 - 2.5,
        )


class HashTest(unittest.TestCase):
    def test_dhash_stable_and_distance(self):
        a = S.dhash64(Image.new("L", (16, 16), 0))
        self.assertEqual(S.hamming64(a, a), 0)
        b1 = S.dhash64(_stripes(False))
        b2 = S.dhash64(_stripes(True))
        self.assertEqual(S.hamming64(b1, b2), 64)
        self.assertEqual(S.dhash64(_stripes(False)), b1)


class SeriesTest(unittest.TestCase):
    def test_anchor_no_chaining(self):
        items = [
            {"path": "a", "taken_at": 0, "dhash": 0},
            {"path": "b", "taken_at": 100, "dhash": 0},
            {"path": "c", "taken_at": 200, "dhash": 0},
        ]
        groups = S.series_cluster(items, max_span_sec=120, max_hash_dist=10)
        self.assertEqual([[x["path"] for x in g] for g in groups], [["a", "b"], ["c"]])

    def test_hash_breaks_series(self):
        items = [
            {"path": "a", "taken_at": 0, "dhash": 0},
            {"path": "b", "taken_at": 10, "dhash": (1 << 64) - 1},
        ]
        groups = S.series_cluster(items, max_span_sec=120, max_hash_dist=10)
        self.assertEqual([[x["path"] for x in g] for g in groups], [["a"], ["b"]])

    def test_sorted_by_time_then_path_without_mutation(self):
        items = [
            {"path": "b", "taken_at": 10, "dhash": 0},
            {"path": "a", "taken_at": 10, "dhash": 0},
            {"path": "c", "taken_at": 20, "dhash": 0},
        ]
        original = copy.deepcopy(items)
        groups = S.series_cluster(items)
        self.assertEqual(
            [[x["path"] for x in g] for g in groups], [["a", "b", "c"]]
        )
        self.assertEqual(items, original)


class SelectTest(unittest.TestCase):
    def _p(
        self,
        path,
        t,
        scene,
        beauty,
        interest,
        quality="good",
        series=0,
        issues=(),
    ):
        return {
            "path": path,
            "taken_at": t,
            "scene": scene,
            "caption": "caption",
            "beauty": beauty,
            "interest": interest,
            "quality": quality,
            "issues": list(issues),
            "series_id": series,
        }

    def test_category_coverage_and_chronology(self):
        photos = [
            self._p("stage1", 100, "stage", 9, 9, series=1),
            self._p("stage2", 300, "stage", 8, 8, series=2),
            self._p("food", 200, "food", 8, 8, series=3),
            self._p("people", 400, "people", 7, 8, series=4),
            self._p("other", 50, "other", 10, 10, series=5),
        ]
        original = copy.deepcopy(photos)
        res = S.select_best(photos, count=4)
        self.assertEqual(
            [p["path"] for p in res["selected"]],
            ["other", "stage1", "food", "people"],
        )
        self.assertEqual(res["reasons"]["stage1"], "cat-first:stage")
        self.assertEqual(res["reasons"]["food"], "cat-first:food")
        self.assertEqual(res["reasons"]["people"], "cat-first:people")
        self.assertEqual(res["reasons"]["other"], "fill+bucket=1")
        self.assertNotIn("stage2", res["reasons"])
        self.assertEqual(photos, original)

    def test_low_score_or_bad_category_not_forced(self):
        photos = [
            self._p("people_good", 10, "people", 8, 8, series=1),
            self._p("food_good", 20, "food", 8, 8, series=2),
            self._p("detail_low", 30, "detail", 2, 2, series=3),
            self._p(
                "exterior_bad", 40, "exterior", 10, 10, quality="bad", series=4
            ),
        ]
        res = S.select_best(photos, count=2)
        self.assertEqual(
            [p["path"] for p in res["selected"]], ["people_good", "food_good"]
        )
        self.assertNotIn("detail_low", res["reasons"])
        self.assertNotIn("exterior_bad", res["reasons"])
        self.assertEqual(res["reasons"]["people_good"], "cat-first:people")
        self.assertEqual(res["reasons"]["food_good"], "cat-first:food")

    def test_more_categories_than_count_picks_top_categories(self):
        photos = [
            self._p("people", 10, "people", 10, 8, series=1),
            self._p("stage", 20, "stage", 8, 8, series=2),
            self._p("food", 30, "food", 8, 8, series=3),
            self._p("interior", 40, "interior", 6, 6, series=4),
        ]
        res = S.select_best(photos, count=2)
        self.assertEqual([p["path"] for p in res["selected"]], ["people", "food"])
        self.assertEqual(res["reasons"]["people"], "cat-first:people")
        self.assertEqual(res["reasons"]["food"], "cat-first:food")
        self.assertNotIn("stage", res["reasons"])

    def test_bucket_cap_two_and_deterministic(self):
        photos = []
        series = 0
        for i in range(8):
            photos.append(
                self._p("s%d" % i, 5 * (i + 1), "other", 9, 8, series=series)
            )
            series += 1
        for i in range(4):
            photos.append(
                self._p("w%d" % i, 41 + i, "other", 2, 2, series=series)
            )
            series += 1
        for i, t in enumerate((150, 250, 350), start=1):
            photos.append(self._p("b%d" % i, t, "other", 5, 5, series=series))
            series += 1
        self.assertEqual(len(photos), 15)
        original = copy.deepcopy(photos)

        res = S.select_best(photos, count=4)
        self.assertEqual(
            [p["path"] for p in res["selected"]], ["s0", "s1", "b1", "b2"]
        )
        self.assertEqual(res["reasons"]["s0"], "fill")
        self.assertEqual(res["reasons"]["s1"], "fill+bucket=1")
        self.assertEqual(res["reasons"]["b1"], "fill+cat>=2")
        self.assertEqual(res["reasons"]["b2"], "fill+cat>=2")
        self.assertEqual(photos, original)

        res_rev = S.select_best(list(reversed(photos)), count=4)
        self.assertEqual(
            [p["path"] for p in res_rev["selected"]],
            [p["path"] for p in res["selected"]],
        )
        self.assertEqual(res_rev["reasons"], res["reasons"])
        self.assertEqual(res_rev["warnings"], res["warnings"])

    def test_time_unreliable_disables_buckets(self):
        photos = [
            self._p("h1", 0, "other", 10, 10, series=1),
            self._p("h2", 10, "other", 10, 10, series=2),
            self._p("h3", 20, "other", 10, 10, series=3),
            self._p("low", 200, "other", 5, 5, series=4),
        ]
        res_time = S.select_best(photos, count=3, time_reliable=True)
        self.assertEqual(
            [p["path"] for p in res_time["selected"]], ["h1", "h2", "low"]
        )
        self.assertEqual(res_time["reasons"]["h2"], "fill+bucket=1")
        self.assertEqual(res_time["reasons"]["low"], "fill+cat>=2")
        self.assertEqual(res_time["warnings"], [])

        res_no_time = S.select_best(photos, count=3, time_reliable=False)
        self.assertEqual(
            [p["path"] for p in res_no_time["selected"]], ["h1", "h2", "h3"]
        )
        self.assertNotIn("bucket", res_no_time["reasons"]["h2"])
        self.assertNotIn("bucket", res_no_time["reasons"]["h3"])
        self.assertEqual(res_no_time["reasons"]["h3"], "fill+cat>=2")

    def test_bucket_relax_warns_when_no_other_buckets(self):
        photos = [
            self._p("a", 0, "other", 9, 9, series=1),
            self._p("b", 0, "other", 8, 8, series=2),
            self._p("c", 0, "other", 7, 7, series=3),
        ]
        res = S.select_best(photos, count=3, time_reliable=True)
        self.assertEqual([p["path"] for p in res["selected"]], ["a", "b", "c"])
        self.assertIn("корзин", " ".join(res["warnings"]))
        self.assertEqual(res["reasons"]["c"], "fill+cat>=2+bucket>=2")
        res_no_time = S.select_best(photos, count=3, time_reliable=False)
        self.assertEqual(res_no_time["warnings"], [])

    def test_fewer_series_than_count_warns(self):
        photos = [
            self._p("a1", 10, "other", 8, 8, series=1),
            self._p("a2", 11, "other", 4, 4, series=1),
            self._p("b1", 20, "other", 7, 7, series=2),
        ]
        res = S.select_best(photos, count=5)
        self.assertEqual([p["path"] for p in res["selected"]], ["a1", "b1"])
        self.assertIn("мало уникальных серий: 2 < 5", res["warnings"])

    def test_reserve_no_bad_and_sorted(self):
        photos = [
            self._p("a", 10, "other", 9, 9, series=1),
            self._p("a2", 15, "other", 4, 4, series=1),
            self._p("c", 30, "other", 8, 8, series=3),
            self._p("b", 20, "other", 7, 7, series=2),
            self._p("d", 40, "other", 10, 10, quality="bad", series=4),
            self._p("e", 50, "other", 6, 6, series=5),
            self._p("f", 60, "other", 5.5, 5.5, series=6),
        ]
        res = S.select_best(photos, count=1, reserve_n=2)
        self.assertEqual([p["path"] for p in res["selected"]], ["a"])
        self.assertEqual([p["path"] for p in res["reserve"]], ["c", "b"])
        self.assertEqual(set(res["reasons"]), {"a"})

    def test_time_unreliable_has_no_bucket_warning(self):
        photos = [
            self._p("a", 0, "other", 10, 10, series=1),
            self._p("b", 10, "other", 9, 9, series=2),
        ]
        res = S.select_best(photos, count=2, time_reliable=False)
        self.assertEqual([p["path"] for p in res["selected"]], ["a", "b"])
        self.assertEqual(res["warnings"], [])

    def test_tie_break_cyrillic_paths(self):
        photos = [
            self._p("кадр_я.jpg", 0, "other", 5, 5, series=1),
            self._p("кадр_а.jpg", 0, "other", 5, 5, series=2),
        ]
        res = S.select_best(photos, count=1, time_reliable=False)
        self.assertEqual([p["path"] for p in res["selected"]], ["кадр_а.jpg"])
        res_rev = S.select_best(list(reversed(photos)), count=1, time_reliable=False)
        self.assertEqual(
            [p["path"] for p in res_rev["selected"]], ["кадр_а.jpg"]
        )


if __name__ == "__main__":
    unittest.main()
