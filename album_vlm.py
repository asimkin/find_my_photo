"""Клиент зрячей LLM для оценки фото через OpenAI-совместимый прокси."""

import base64
import io
import json
import os
import random
import time
import urllib.error
import urllib.request
from datetime import datetime

from PIL import Image, ImageOps

from album_select import VALID_ISSUES, VALID_SCENES, dhash64

DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_BASE_URL = "https://ai-proxy.vk.team/v1"
PROMPT_VERSION = "v1"
REVIEW_PROMPT_VERSION = "v1"
MODEL_PRICES = {"gpt-6-luna": (0.10, 0.50)}

VALID_QUALITIES = ("good", "ok", "bad")
MAX_CAPTION_LEN = 200

_SYSTEM_PROMPT = (
    "Ты эксперт-фотограф и арт-директор. Оцениваешь кадры с мероприятий: "
    "свет, композицию, цвет, эмоцию и уникальность момента. Отвечай ТОЛЬКО "
    "валидным JSON-объектом без markdown-обёртки и пояснений."
)

_USER_PROMPT = (
    "Оцени это фото. Верни строго JSON-объект по схеме:\n"
    "{\n"
    '  "scene": "stage|people|food|interior|exterior|group|detail|other",\n'
    '  "caption": "краткое описание по-русски, 3–8 слов",\n'
    '  "beauty": 1,\n'
    '  "interest": 1,\n'
    '  "quality": "good|ok|bad",\n'
    '  "issues": ["blur","closed_eyes","bad_crop","overexposed",'
    '"underexposed","noise","obstruction"]\n'
    "}\n"
    "beauty — красота кадра (свет, композиция, цвет), 1–10.\n"
    "interest — захватывающий момент (эмоция, действие, уникальность), 1–10.\n"
    "scene — одна из категорий из схемы.\n"
    "quality — общее качество снимка: good, ok или bad.\n"
    "issues — только видимые дефекты из перечисленных; пустой список, если их нет."
)

_CLARIFY_PROMPT = (
    "Предыдущий ответ не удалось разобрать как корректный JSON по схеме. "
    "Верни ТОЛЬКО валидный JSON-объект строго по указанной схеме, "
    "без markdown-обёртки и пояснений."
)

_REVIEW_SYSTEM_PROMPT = (
    "Ты эксперт-фотограф. Сравниваешь кадры с мероприятий и находишь "
    "семантические дубли. Отвечай ТОЛЬКО валидным JSON-объектом без "
    "markdown-обёртки и пояснений."
)

_REVIEW_USER_PROMPT = (
    "На изображении — контактный лист с пронумерованными плитками 1..N.\n"
    "Найди группы фотографий, которые по сути одинаковые: один и тот же "
    "человек или одни и те же люди в той же сцене, одна и та же "
    "активность, стол, выступление или момент, даже если кадры сняты с "
    "другого ракурса, другой камерой или в другое время.\n"
    "НЕ объединяй просто фотографии одной категории: два разных спикера, "
    "разные люди за разными столами — не дубли.\n"
    "В сомнении не объединяй.\n"
    "Верни строго JSON-объект по схеме:\n"
    "{\n"
    '  "duplicate_groups": [{"indices": [1, 2, 3], "reason": "кратко по-русски"}]\n'
    "}\n"
    "indices — номера плиток (1-based), минимум 2 элемента в группе. "
    'Если дублей нет — {"duplicate_groups": []}.'
)


class VlmError(Exception):
    """Ошибка оценки одного фото (повторяемая/локальная)."""


class FatalVlmError(VlmError):
    """Фатальная ошибка API: продолжать прогон нельзя."""


def resolve_api_key(env=None):
    """Взять ключ API из LLM_PROXY_API_KEY; пусто — фатальная ошибка."""
    env = os.environ if env is None else env
    key = (env.get("LLM_PROXY_API_KEY") or "").strip()
    if not key:
        raise FatalVlmError("Не задана переменная окружения LLM_PROXY_API_KEY")
    return key


def resolve_base_url(env=None):
    """Взять base URL из LLM_PROXY_BASE_URL или вернуть дефолт."""
    env = os.environ if env is None else env
    value = (env.get("LLM_PROXY_BASE_URL") or "").strip()
    if not value:
        return DEFAULT_BASE_URL
    return value.rstrip("/")


def read_exif_time(path):
    """Вернуть DateTimeOriginal из EXIF как локальный timestamp или None."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            raw = None
            try:
                raw = exif.get_ifd(0x8769).get(36867)
            except Exception:
                raw = None
            if not raw:
                raw = exif.get(36867)
        if not raw:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        raw = str(raw).strip().strip("\x00")
        return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S").timestamp()
    except Exception:
        return None


def prepare_image_bytes(path, max_side=768, quality=85):
    """Уменьшить фото для модели (с учётом EXIF-поворота) и посчитать dHash."""
    with Image.open(path) as img:
        fixed = ImageOps.exif_transpose(img)
        rgb = fixed.convert("RGB")
        image_hash = dhash64(rgb)
        rgb.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), image_hash


def build_request_body(jpeg, model=DEFAULT_MODEL, use_json_format=True):
    """Собрать тело запроса /chat/completions с текстом и data URL изображения."""
    b64 = base64.b64encode(jpeg).decode("ascii")
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": _USER_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + b64},
                    },
                ],
            },
        ],
    }
    if use_json_format:
        body["response_format"] = {"type": "json_object"}
    return body


def build_review_body(
    jpeg, tile_meta="", model=DEFAULT_MODEL, use_json_format=True
):
    """Собрать тело запроса семантического ревью контактного листа."""
    b64 = base64.b64encode(jpeg).decode("ascii")
    text = _REVIEW_USER_PROMPT
    if tile_meta:
        text = text + "\n\nОписание плиток:\n" + tile_meta
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": _REVIEW_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + b64
                        },
                    },
                ],
            },
        ],
    }
    if use_json_format:
        body["response_format"] = {"type": "json_object"}
    return body


def _strip_fences(text):
    s = text.strip()
    if not s.startswith("```"):
        return s
    first_newline = s.find("\n")
    if first_newline == -1:
        inner = s[3:]
        if inner.lower().startswith("json"):
            inner = inner[4:]
        if inner.rstrip().endswith("```"):
            inner = inner.rstrip()[:-3]
        return inner.strip()
    inner = s[first_newline + 1 :].rstrip()
    if inner.endswith("```"):
        inner = inner[:-3]
    return inner.strip()


def _extract_json_object(text):
    s = _strip_fences(text)
    start = s.find("{")
    if start < 0:
        raise VlmError("В ответе модели нет JSON-объекта")
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(s)):
        ch = s[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : idx + 1]
    raise VlmError("Незакрытый JSON-объект в ответе модели")


def _coerce_score(value, name):
    if isinstance(value, bool):
        raise VlmError("Некорректное поле %s в ответе модели" % name)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise VlmError("Некорректное поле %s в ответе модели" % name)
    if number != number or number in (float("inf"), float("-inf")):
        raise VlmError("Некорректное поле %s в ответе модели" % name)
    return max(1, min(10, int(round(number))))


def parse_analysis_response(content):
    """Устойчиво разобрать и провалидировать JSON-ответ модели."""
    if not isinstance(content, str) or not content.strip():
        raise VlmError("Пустой ответ модели")
    raw = _extract_json_object(content)
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise VlmError("Невалидный JSON в ответе модели: %s" % exc)
    if not isinstance(data, dict):
        raise VlmError("Ответ модели не является JSON-объектом")
    if "beauty" not in data or "interest" not in data:
        raise VlmError("В ответе модели нет обязательных полей beauty/interest")

    beauty = _coerce_score(data.get("beauty"), "beauty")
    interest = _coerce_score(data.get("interest"), "interest")

    scene = data.get("scene")
    if not isinstance(scene, str) or scene not in VALID_SCENES:
        scene = "other"

    caption = data.get("caption")
    if not isinstance(caption, str):
        caption = ""
    caption = caption.strip()[:MAX_CAPTION_LEN]

    quality = data.get("quality")
    if not isinstance(quality, str) or quality not in VALID_QUALITIES:
        quality = "ok"

    issues = []
    raw_issues = data.get("issues")
    if isinstance(raw_issues, (list, tuple)):
        for item in raw_issues:
            if (
                isinstance(item, str)
                and item in VALID_ISSUES
                and item not in issues
            ):
                issues.append(item)

    return {
        "scene": scene,
        "caption": caption,
        "beauty": beauty,
        "interest": interest,
        "quality": quality,
        "issues": issues,
    }


def parse_review_response(content):
    """Разобрать ответ модели со списком групп семантических дублей."""
    if not isinstance(content, str) or not content.strip():
        raise VlmError("Пустой ответ модели")
    raw = _extract_json_object(content)
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise VlmError("Невалидный JSON в ответе модели: %s" % exc)
    if not isinstance(data, dict):
        raise VlmError("Ответ модели не является JSON-объектом")
    if "duplicate_groups" not in data:
        raise VlmError("В ответе модели нет поля duplicate_groups")
    raw_groups = data.get("duplicate_groups")
    if not isinstance(raw_groups, (list, tuple)):
        raise VlmError("Поле duplicate_groups в ответе модели не является списком")

    groups = []
    seen = set()
    for item in raw_groups:
        if not isinstance(item, dict):
            continue
        raw_indices = item.get("indices")
        if not isinstance(raw_indices, (list, tuple)):
            continue
        indices = []
        for value in raw_indices:
            if isinstance(value, bool) or not isinstance(value, int):
                continue
            if value < 1:
                continue
            if value not in indices:
                indices.append(value)
        if len(indices) < 2:
            continue
        key = tuple(sorted(indices))
        if key in seen:
            continue
        seen.add(key)
        reason = item.get("reason")
        if not isinstance(reason, str):
            reason = ""
        reason = reason.strip()[:MAX_CAPTION_LEN]
        groups.append({"indices": indices, "reason": reason})
    return groups


def _sanitize(text, api_key):
    if api_key:
        text = text.replace(api_key, "***")
    return text


def _http_error_message(status, body, api_key):
    body = _sanitize(body, api_key)
    return "HTTP %d: %s" % (status, body[:200])


def _read_http_error_body(exc):
    try:
        raw = exc.read()
    except Exception:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace")
    return raw or ""


def _close_quietly(resp):
    close = getattr(resp, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception:
        pass


def _retry_after_seconds(headers):
    if not headers:
        return None
    try:
        value = headers.get("Retry-After")
    except Exception:
        return None
    if value is None:
        return None
    try:
        seconds = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return max(0.0, seconds)


def _backoff_delay(failures):
    base = min(60, 2 ** (failures - 1))
    return base + random.uniform(0.0, 0.5)


def _extract_content(data):
    if not isinstance(data, dict):
        return None
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    return content if isinstance(content, str) else None


def _extract_usage(data):
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        usage = {}

    def as_int(key):
        try:
            return int(usage.get(key) or 0)
        except (TypeError, ValueError):
            return 0

    return {
        "prompt_tokens": as_int("prompt_tokens"),
        "completion_tokens": as_int("completion_tokens"),
    }


def _chat_completion(
    build_body,
    parse_content,
    *,
    api_key,
    base_url=None,
    model=DEFAULT_MODEL,
    timeout=60,
    max_attempts=4,
    sleep=time.sleep,
    opener=urllib.request.urlopen,
):
    """Общий транспорт /chat/completions: ретраи, фолбэк и разбор ответа."""
    if not api_key or not str(api_key).strip():
        raise FatalVlmError("Не задан API-ключ")
    api_key = str(api_key)
    url = (base_url or DEFAULT_BASE_URL).rstrip("/") + "/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key,
    }

    use_json_format = True
    extra_messages = []
    parse_retried = False
    retryable_failures = 0

    def handle_network_error(exc):
        nonlocal retryable_failures
        retryable_failures += 1
        message = _sanitize("Сетевая ошибка: %s" % exc, api_key)
        if retryable_failures >= max_attempts:
            raise VlmError(message)
        sleep(_backoff_delay(retryable_failures))

    while True:
        body = build_body(model, use_json_format)
        if extra_messages:
            body["messages"].extend(extra_messages)
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers=headers, method="POST"
        )
        try:
            resp = opener(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            status = exc.code
            body_text = _read_http_error_body(exc)
            lowered = body_text.lower()
            if status in (401, 403):
                raise FatalVlmError(_http_error_message(status, body_text, api_key))
            if (
                status == 429
                and "limit on your personal key has been exceeded" in lowered
            ):
                raise FatalVlmError(_http_error_message(status, body_text, api_key))
            if (
                status == 400
                and use_json_format
                and "response_format" in body_text
            ):
                use_json_format = False
                continue
            if status == 429 or 500 <= status <= 599:
                retryable_failures += 1
                if retryable_failures >= max_attempts:
                    raise VlmError(
                        _http_error_message(status, body_text, api_key)
                    )
                delay = _retry_after_seconds(getattr(exc, "headers", None))
                if delay is None:
                    delay = _backoff_delay(retryable_failures)
                sleep(delay)
                continue
            raise VlmError(_http_error_message(status, body_text, api_key))
        except (urllib.error.URLError, OSError) as exc:
            handle_network_error(exc)
            continue

        try:
            raw = resp.read()
        except (urllib.error.URLError, OSError) as exc:
            handle_network_error(exc)
            continue
        finally:
            _close_quietly(resp)

        if isinstance(raw, bytes):
            text = raw.decode("utf-8", "replace")
        else:
            text = raw or ""
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            data = None

        content = _extract_content(data)
        try:
            if content is None:
                raise VlmError("В ответе модели нет текста content")
            parsed = parse_content(content)
        except VlmError:
            if parse_retried:
                raise
            parse_retried = True
            extra_messages = list(extra_messages) + [
                {"role": "user", "content": _CLARIFY_PROMPT}
            ]
            continue
        return parsed, _extract_usage(data)


def call_vlm(
    jpeg,
    *,
    api_key,
    base_url=None,
    model=DEFAULT_MODEL,
    timeout=60,
    max_attempts=4,
    sleep=time.sleep,
    opener=urllib.request.urlopen,
):
    """Отправить JPEG в модель, вернуть разобранный анализ и usage."""
    def build_body(model_name, use_json_format):
        return build_request_body(
            jpeg, model=model_name, use_json_format=use_json_format
        )

    analysis, usage = _chat_completion(
        build_body,
        parse_analysis_response,
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout=timeout,
        max_attempts=max_attempts,
        sleep=sleep,
        opener=opener,
    )
    return {"analysis": analysis, "usage": usage}


def call_vlm_review(
    jpeg,
    *,
    tile_meta="",
    api_key,
    base_url=None,
    model=DEFAULT_MODEL,
    timeout=120,
    max_attempts=4,
    sleep=time.sleep,
    opener=urllib.request.urlopen,
):
    """Отправить контактный лист на семантическое ревью, вернуть группы."""
    def build_body(model_name, use_json_format):
        return build_review_body(
            jpeg,
            tile_meta=tile_meta,
            model=model_name,
            use_json_format=use_json_format,
        )

    groups, usage = _chat_completion(
        build_body,
        parse_review_response,
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout=timeout,
        max_attempts=max_attempts,
        sleep=sleep,
        opener=opener,
    )
    return {"groups": groups, "usage": usage}
