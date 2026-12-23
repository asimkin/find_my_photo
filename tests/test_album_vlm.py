import io
import json
import os
import tempfile
import unittest
import urllib.error
from datetime import datetime

from PIL import Image, ImageOps

import album_vlm as V
from album_select import dhash64


VALID_CONTENT = (
    '{"scene":"stage","caption":"Сцена","beauty":8,"interest":7,'
    '"quality":"good","issues":[]}'
)


class _Resp:
    def __init__(self, payload, status=200):
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self):
        return self._raw

    def close(self):
        pass

    def getcode(self):
        return self.status


def _completion(content, usage=None):
    payload = {"choices": [{"message": {"content": content}}]}
    if usage is not None:
        payload["usage"] = usage
    return payload


def _ok(payload):
    return lambda *a, **kw: _Resp(payload)


def _http_error(status, body, headers=None):
    def fn(*a, **kw):
        fp = io.BytesIO(body.encode("utf-8"))
        raise urllib.error.HTTPError(
            "https://ai-proxy.vk.team/v1/chat/completions",
            status,
            "error",
            headers or {},
            fp,
        )

    return fn


def _raises(exc):
    def fn(*a, **kw):
        raise exc

    return fn


class FakeOpener:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.timeouts = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        self.timeouts.append(timeout)
        if not self.outcomes:
            raise AssertionError("неожиданный лишний HTTP-вызов")
        outcome = self.outcomes.pop(0)
        return outcome(req, timeout)


class ParseTest(unittest.TestCase):
    def test_fenced_and_clamped(self):
        content = (
            '```json\n{"scene":"stadium","caption":"  Зал  ","beauty":11,'
            '"interest":"4","quality":"weird","issues":["blur","x"]}\n```'
        )
        a = V.parse_analysis_response(content)
        self.assertEqual(a["scene"], "other")
        self.assertEqual(a["beauty"], 10)
        self.assertEqual(a["interest"], 4)
        self.assertEqual(a["quality"], "ok")
        self.assertEqual(a["issues"], ["blur"])
        self.assertEqual(a["caption"], "Зал")

    def test_missing_required_raises(self):
        with self.assertRaises(V.VlmError):
            V.parse_analysis_response('{"scene":"people"}')
        with self.assertRaises(V.VlmError):
            V.parse_analysis_response("not json")
        with self.assertRaises(V.VlmError):
            V.parse_analysis_response('{"scene":"people" "beauty":5}')

    def test_single_line_fence_and_trailing_text(self):
        content = (
            '```json {"scene":"food","caption":"Стол","beauty":6,'
            '"interest":5,"quality":"good","issues":[]} ``` и комментарий'
        )
        a = V.parse_analysis_response(content)
        self.assertEqual(a["scene"], "food")
        self.assertEqual(a["beauty"], 6)
        content = (
            'Вот результат: {"scene":"group","caption":"Группа",'
            '"beauty":"6.6","interest":5}'
        )
        a = V.parse_analysis_response(content)
        self.assertEqual(a["scene"], "group")
        self.assertEqual(a["beauty"], 7)

    def test_caption_truncated_and_float_scores(self):
        content = json.dumps(
            {
                "scene": "people",
                "caption": "  " + "я" * 250,
                "beauty": 3.9,
                "interest": 0,
                "quality": "bad",
                "issues": ["blur", "blur", "closed_eyes"],
            }
        )
        a = V.parse_analysis_response(content)
        self.assertEqual(len(a["caption"]), 200)
        self.assertEqual(a["scene"], "people")
        self.assertEqual(a["beauty"], 4)
        self.assertEqual(a["interest"], 1)
        self.assertEqual(a["quality"], "bad")
        self.assertEqual(a["issues"], ["blur", "closed_eyes"])


class ConfigTest(unittest.TestCase):
    def test_api_key_and_base_url(self):
        self.assertEqual(V.resolve_api_key({"LLM_PROXY_API_KEY": "k"}), "k")
        for env in ({}, {"LLM_PROXY_API_KEY": ""}, {"LLM_PROXY_API_KEY": "  "}):
            with self.assertRaises(V.FatalVlmError) as cm:
                V.resolve_api_key(env)
            self.assertIn("LLM_PROXY_API_KEY", str(cm.exception))
        self.assertEqual(V.resolve_base_url({}), V.DEFAULT_BASE_URL)
        self.assertEqual(
            V.resolve_base_url({"LLM_PROXY_BASE_URL": "http://x/v1/"}),
            "http://x/v1",
        )


class ImageTest(unittest.TestCase):
    def _make_jpeg(self, w, h, orientation=None, dt=None, via_ifd=False):
        img = Image.new("RGB", (w, h))
        px = img.load()
        for y in range(h):
            for x in range(w):
                px[x, y] = ((x * 7) % 256, (y * 5) % 256, ((x + y) * 3) % 256)
        exif = Image.Exif()
        if orientation is not None:
            exif[274] = orientation
        if dt is not None:
            if via_ifd:
                exif.get_ifd(0x8769)[36867] = dt
            else:
                exif[36867] = dt
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        tmp.close()
        try:
            img.save(tmp.name, format="JPEG", exif=exif, quality=95)
        except Exception:
            os.unlink(tmp.name)
            raise
        self.addCleanup(lambda: os.path.exists(tmp.name) and os.unlink(tmp.name))
        return tmp.name

    def test_exif_time_and_resize(self):
        dt = "2026:11:20 18:00:00"
        expected_ts = datetime(2026, 11, 20, 18, 0, 0).timestamp()
        p_top = self._make_jpeg(900, 500, orientation=6, dt=dt)
        self.assertAlmostEqual(V.read_exif_time(p_top), expected_ts, places=3)
        p_ifd = self._make_jpeg(900, 500, dt=dt, via_ifd=True)
        self.assertAlmostEqual(V.read_exif_time(p_ifd), expected_ts, places=3)
        p_plain = self._make_jpeg(40, 30)
        self.assertIsNone(V.read_exif_time(p_plain))

        with Image.open(p_top) as orig:
            expected_hash = dhash64(ImageOps.exif_transpose(orig).convert("RGB"))
        data, image_hash = V.prepare_image_bytes(p_top, max_side=768, quality=85)
        self.assertEqual(image_hash, expected_hash)
        self.assertTrue(data.startswith(b"\xff\xd8"))
        with Image.open(io.BytesIO(data)) as out:
            self.assertEqual(out.format, "JPEG")
            w, hgt = out.size
            self.assertLessEqual(max(w, hgt), 768)
            self.assertEqual(max(w, hgt), 768)
            self.assertGreater(hgt, w)


class HttpTest(unittest.TestCase):
    def _call(self, fake, sleeps, **kw):
        return V.call_vlm(
            b"jpeg-bytes",
            api_key="fake-key",
            opener=fake,
            sleep=sleeps.append,
            **kw,
        )

    def _body(self, req):
        return json.loads(req.data.decode("utf-8"))

    def test_success_and_usage(self):
        sleeps = []
        fake = FakeOpener(
            [
                _ok(
                    _completion(
                        VALID_CONTENT,
                        {"prompt_tokens": 120, "completion_tokens": 30},
                    )
                )
            ]
        )
        res = self._call(fake, sleeps)
        self.assertEqual(
            res["usage"], {"prompt_tokens": 120, "completion_tokens": 30}
        )
        self.assertEqual(res["analysis"]["scene"], "stage")
        self.assertEqual(res["analysis"]["beauty"], 8)
        self.assertEqual(res["analysis"]["interest"], 7)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(fake.timeouts, [60])
        self.assertEqual(sleeps, [])
        req = fake.requests[0]
        self.assertTrue(req.full_url.endswith("/chat/completions"))
        self.assertEqual(
            req.get_header("Authorization"), "Bearer " + "fake-key"
        )
        body = self._body(req)
        self.assertEqual(body["model"], V.DEFAULT_MODEL)
        self.assertNotIn("temperature", body)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["messages"][0]["role"], "system")
        user = body["messages"][1]
        self.assertEqual(user["role"], "user")
        self.assertEqual(user["content"][0]["type"], "text")
        self.assertIn('"beauty"', user["content"][0]["text"])
        self.assertNotIn("has_people", user["content"][0]["text"])
        self.assertTrue(
            user["content"][1]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )
        )

    def test_missing_usage_defaults_to_zero(self):
        sleeps = []
        fake = FakeOpener([_ok(_completion(VALID_CONTENT))])
        res = self._call(fake, sleeps)
        self.assertEqual(
            res["usage"], {"prompt_tokens": 0, "completion_tokens": 0}
        )

    def test_401_fatal_no_retry(self):
        sleeps = []
        fake = FakeOpener([_http_error(401, "unauthorized")])
        with self.assertRaises(V.FatalVlmError):
            self._call(fake, sleeps)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(sleeps, [])

    def test_429_personal_key_limit_fatal_no_retry(self):
        sleeps = []
        fake = FakeOpener(
            [
                _http_error(
                    429,
                    '{"error":"limit on your personal key has been exceeded"}',
                    {"Retry-After": "5"},
                )
            ]
        )
        with self.assertRaises(V.FatalVlmError):
            self._call(fake, sleeps)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(sleeps, [])

    def test_429_tpm_retries_with_retry_after(self):
        sleeps = []
        fake = FakeOpener(
            [
                _http_error(
                    429,
                    "Rate limit exceeded: 480000 input tokens per minute",
                    {"Retry-After": "3"},
                ),
                _ok(_completion(VALID_CONTENT, {"prompt_tokens": 5, "completion_tokens": 2})),
            ]
        )
        res = self._call(fake, sleeps)
        self.assertEqual(res["analysis"]["scene"], "stage")
        self.assertEqual(len(fake.requests), 2)
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 3.0, places=3)

    def test_500_retries_then_vlm_error(self):
        sleeps = []
        fake = FakeOpener(
            [_http_error(500, "boom") for _ in range(4)]
        )
        with self.assertRaises(V.VlmError) as cm:
            self._call(fake, sleeps, max_attempts=4)
        self.assertNotIsInstance(cm.exception, V.FatalVlmError)
        self.assertEqual(len(fake.requests), 4)
        self.assertEqual(len(sleeps), 3)
        self.assertTrue(all(s > 0 for s in sleeps))

    def test_400_response_format_fallback(self):
        sleeps = []
        fake = FakeOpener(
            [
                _http_error(400, '{"error":"unknown parameter response_format"}'),
                _ok(_completion(VALID_CONTENT)),
            ]
        )
        res = self._call(fake, sleeps)
        self.assertEqual(res["analysis"]["scene"], "stage")
        self.assertEqual(len(fake.requests), 2)
        self.assertIn("response_format", self._body(fake.requests[0]))
        self.assertNotIn("response_format", self._body(fake.requests[1]))
        self.assertEqual(sleeps, [])

    def test_bad_content_retried_once(self):
        sleeps = []
        fake = FakeOpener(
            [
                _ok(_completion("not json at all")),
                _ok(_completion("still not json")),
            ]
        )
        with self.assertRaises(V.VlmError):
            self._call(fake, sleeps)
        self.assertEqual(len(fake.requests), 2)
        first_msgs = self._body(fake.requests[0])["messages"]
        second_msgs = self._body(fake.requests[1])["messages"]
        self.assertGreater(len(second_msgs), len(first_msgs))
        self.assertEqual(second_msgs[-1]["role"], "user")

    def test_message_never_contains_key(self):
        api_key = "sk-super-secret-key"
        fake = FakeOpener([_http_error(401, "denied for " + api_key)])
        with self.assertRaises(V.FatalVlmError) as cm:
            V.call_vlm(
                b"jpeg", api_key=api_key, opener=fake, sleep=lambda s: None
            )
        msg = str(cm.exception)
        self.assertNotIn(api_key, msg)
        self.assertNotIn("Bearer", msg)

        fake = FakeOpener([_raises(urllib.error.URLError("boom " + api_key))])
        with self.assertRaises(V.VlmError) as cm:
            V.call_vlm(
                b"jpeg",
                api_key=api_key,
                max_attempts=1,
                opener=fake,
                sleep=lambda s: None,
            )
        self.assertNotIn(api_key, str(cm.exception))


class ReviewBodyTest(unittest.TestCase):
    def test_body_has_no_temperature_and_includes_meta_and_images(self):
        body = V.build_review_body(
            [b"jpeg-a", b"jpeg-b"], tile_meta="1. 10:00, people, a.jpg"
        )
        self.assertEqual(body["model"], V.DEFAULT_MODEL)
        self.assertNotIn("temperature", body)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(
            body["messages"][0]["content"],
            "Ты эксперт-фотограф. Отвечай только JSON.",
        )
        user = body["messages"][1]
        self.assertEqual(user["role"], "user")
        content = user["content"]
        self.assertEqual(len(content), 5)
        text = content[0]["text"]
        self.assertIn("главному объекту/теме", text)
        self.assertIn("duplicate_groups", text)
        self.assertIn("1. 10:00, people, a.jpg", text)
        self.assertIn("Метаданные фото:", text)
        self.assertEqual(content[1], {"type": "text", "text": "Фото 1"})
        self.assertEqual(
            content[2]["image_url"]["url"],
            "data:image/jpeg;base64,"
            + __import__("base64").b64encode(b"jpeg-a").decode("ascii"),
        )
        self.assertEqual(content[3], {"type": "text", "text": "Фото 2"})
        self.assertEqual(
            content[4]["image_url"]["url"],
            "data:image/jpeg;base64,"
            + __import__("base64").b64encode(b"jpeg-b").decode("ascii"),
        )

    def test_body_without_json_format_and_meta(self):
        body = V.build_review_body(
            [b"jpeg"], model="other-model", use_json_format=False
        )
        self.assertEqual(body["model"], "other-model")
        self.assertNotIn("response_format", body)
        self.assertNotIn("temperature", body)
        text = body["messages"][1]["content"][0]["text"]
        self.assertNotIn("Метаданные фото:", text)


class ParseReviewResponseTest(unittest.TestCase):
    def test_valid_and_empty(self):
        content = json.dumps(
            {
                "duplicate_groups": [
                    {"indices": [1, 2], "reason": " один человек "},
                    {"indices": [3, 4, 5], "reason": "стол"},
                ]
            },
            ensure_ascii=False,
        )
        parsed = V.parse_review_response(content)
        self.assertEqual(
            parsed,
            [
                {"indices": [1, 2], "reason": "один человек"},
                {"indices": [3, 4, 5], "reason": "стол"},
            ],
        )
        self.assertEqual(
            V.parse_review_response('{"duplicate_groups": []}'), []
        )

    def test_fenced_wrapper(self):
        content = (
            '```json\n{"duplicate_groups": [{"indices": [2, 1], '
            '"reason": "дубль"}]}\n```'
        )
        self.assertEqual(
            V.parse_review_response(content),
            [{"indices": [2, 1], "reason": "дубль"}],
        )

    def test_bad_top_level_raises(self):
        for content in (
            "not json",
            "[1, 2, 3]",
            '"string"',
            '{"groups": []}',
            '{"duplicate_groups": {}}',
            '{"duplicate_groups": "x"}',
            "",
            "   ",
        ):
            with self.assertRaises(V.VlmError):
                V.parse_review_response(content)

    def test_malformed_groups_skipped(self):
        content = json.dumps(
            {
                "duplicate_groups": [
                    "bad",
                    {"indices": "1,2", "reason": "x"},
                    {"indices": [1], "reason": "x"},
                    {"indices": [1, 1], "reason": "x"},
                    {"indices": [2, 3], "reason": 42},
                ]
            }
        )
        self.assertEqual(
            V.parse_review_response(content),
            [{"indices": [2, 3], "reason": ""}],
        )

    def test_indices_cleaned_and_deduplicated(self):
        content = json.dumps(
            {
                "duplicate_groups": [
                    {
                        "indices": [2, "3", 2, 0, -5, True, 4.5, 1],
                        "reason": "r",
                    }
                ]
            }
        )
        self.assertEqual(
            V.parse_review_response(content),
            [{"indices": [2, 1], "reason": "r"}],
        )

    def test_reason_truncated(self):
        content = json.dumps(
            {
                "duplicate_groups": [
                    {"indices": [1, 2], "reason": "я" * 250},
                    {"indices": [3, 4], "reason": None},
                ]
            }
        )
        parsed = V.parse_review_response(content)
        self.assertEqual(len(parsed[0]["reason"]), 200)
        self.assertEqual(parsed[1]["reason"], "")

    def test_duplicate_sets_deduplicated(self):
        content = json.dumps(
            {
                "duplicate_groups": [
                    {"indices": [1, 2], "reason": "первый"},
                    {"indices": [2, 1], "reason": "второй"},
                ]
            }
        )
        self.assertEqual(
            V.parse_review_response(content),
            [{"indices": [1, 2], "reason": "первый"}],
        )


class CallVlmReviewTest(unittest.TestCase):
    def _call(self, fake, sleeps, **kw):
        return V.call_vlm_review(
            [b"jpeg-a", b"jpeg-b"],
            tile_meta="1. 10:00, people, a.jpg",
            api_key="review-key-123",
            opener=fake,
            sleep=sleeps.append,
            **kw,
        )

    def _body(self, req):
        return json.loads(req.data.decode("utf-8"))

    def test_success_and_usage(self):
        sleeps = []
        fake = FakeOpener(
            [
                _ok(
                    _completion(
                        '{"duplicate_groups":[{"indices":[1,2],"reason":"одно"}]}',
                        {"prompt_tokens": 50, "completion_tokens": 10},
                    )
                )
            ]
        )
        res = self._call(fake, sleeps)
        self.assertEqual(
            res,
            {
                "groups": [{"indices": [1, 2], "reason": "одно"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(fake.timeouts, [120])
        body = self._body(fake.requests[0])
        self.assertNotIn("temperature", body)
        content = body["messages"][1]["content"]
        self.assertIn("duplicate_groups", content[0]["text"])
        self.assertEqual(content[1], {"type": "text", "text": "Фото 1"})
        self.assertEqual(content[3], {"type": "text", "text": "Фото 2"})

    def test_401_fatal_no_retry(self):
        sleeps = []
        fake = FakeOpener([_http_error(401, "unauthorized")])
        with self.assertRaises(V.FatalVlmError):
            self._call(fake, sleeps)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(sleeps, [])

    def test_429_personal_key_fatal_no_retry(self):
        sleeps = []
        fake = FakeOpener(
            [
                _http_error(
                    429,
                    '{"error":"limit on your personal key has been exceeded"}',
                    {"Retry-After": "5"},
                )
            ]
        )
        with self.assertRaises(V.FatalVlmError):
            self._call(fake, sleeps)
        self.assertEqual(len(fake.requests), 1)
        self.assertEqual(sleeps, [])

    def test_500_retries(self):
        sleeps = []
        fake = FakeOpener(
            [
                _http_error(500, "boom"),
                _http_error(500, "boom"),
                _ok(_completion('{"duplicate_groups": []}')),
            ]
        )
        res = self._call(fake, sleeps)
        self.assertEqual(res["groups"], [])
        self.assertEqual(len(fake.requests), 3)
        self.assertEqual(len(sleeps), 2)

    def test_bad_json_retried_once_then_vlm_error(self):
        sleeps = []
        fake = FakeOpener(
            [
                _ok(_completion("not json")),
                _ok(_completion("still not json")),
            ]
        )
        with self.assertRaises(V.VlmError) as cm:
            self._call(fake, sleeps)
        self.assertNotIsInstance(cm.exception, V.FatalVlmError)
        self.assertEqual(len(fake.requests), 2)
        second_msgs = self._body(fake.requests[1])["messages"]
        self.assertGreater(
            len(second_msgs),
            len(self._body(fake.requests[0])["messages"]),
        )
        self.assertEqual(second_msgs[-1]["role"], "user")

    def test_message_never_contains_key(self):
        api_key = "review-key-123"
        fake = FakeOpener([_http_error(401, "denied for " + api_key)])
        with self.assertRaises(V.FatalVlmError) as cm:
            V.call_vlm_review(
                [b"jpeg"],
                api_key=api_key,
                opener=fake,
                sleep=lambda s: None,
            )
        self.assertNotIn(api_key, str(cm.exception))
        self.assertNotIn("Bearer", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
