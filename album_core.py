"""Оркестрация Find My Album: сбор фото, кеш, пул анализа и отчёт."""

import json
import os
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime

from album_report import estimate_cost, write_outputs
from album_select import score_photo, select_best, series_cluster
from album_semantic import (
    REVIEW_IMAGE_SIZE,
    build_review_images,
    resolve_duplicate_groups,
    review_signature,
    tile_metadata,
)
from album_vlm import (
    DEFAULT_MODEL,
    PROMPT_VERSION,
    REVIEW_PROMPT_VERSION,
    FatalVlmError,
    VlmError,
    call_vlm,
    call_vlm_review,
    prepare_image_bytes,
    read_exif_time,
    resolve_api_key,
    resolve_base_url,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}
DEFAULT_OUTPUT_NAME = "album_picks"
CACHE_FILE = "analysis.jsonl"
REVIEW_CACHE_FILE = "dedup_review.json"
FIND_RESULTS_DIR = "find_results"

_MAX_CONSECUTIVE_FAILURES = 10


def collect_album_photos(folder, exclude_dirs=None):
    """Рекурсивно собрать пути фото, исключив выходные папки и find_results."""
    folder = os.fspath(folder)
    excluded = [os.path.abspath(os.fspath(item)) for item in (exclude_dirs or ())]
    excluded.append(os.path.abspath(os.path.join(folder, FIND_RESULTS_DIR)))

    def is_excluded(path):
        path_abs = os.path.abspath(path)
        for directory in excluded:
            try:
                if os.path.commonpath([path_abs, directory]) == directory:
                    return True
            except ValueError:
                continue
        return False

    photos = []
    for root, _dirs, files in os.walk(folder):
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            if ext not in IMAGE_EXTENSIONS:
                continue
            path = os.path.join(root, name)
            if is_excluded(path):
                continue
            photos.append(path)
    photos.sort()
    return photos


def cache_key(path, size, mtime_ns):
    """Ключ записи кеша: абсолютный путь, размер и mtime_ns."""
    return "%s|%s|%s" % (os.path.abspath(os.fspath(path)), size, mtime_ns)


def _write_cache_header(cache_path, header):
    parent = os.path.dirname(os.path.abspath(cache_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"_header": header}, ensure_ascii=False) + "\n")
        fh.flush()


def load_cache(cache_path, header):
    """Загрузить кеш; при отсутствии/несовпадении заголовка сбросить файл."""
    cache_path = os.fspath(cache_path)
    try:
        with open(cache_path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        _write_cache_header(cache_path, header)
        return {}

    if not lines:
        _write_cache_header(cache_path, header)
        return {}
    try:
        first = json.loads(lines[0])
    except (TypeError, ValueError):
        _write_cache_header(cache_path, header)
        return {}
    stored = first.get("_header") if isinstance(first, dict) else None
    if not isinstance(stored, dict) or any(
        stored.get(field) != header.get(field)
        for field in ("model", "prompt_version", "image_size")
    ):
        _write_cache_header(cache_path, header)
        return {}

    cache = {}
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except (TypeError, ValueError):
            continue
        if not isinstance(entry, dict):
            continue
        key = entry.get("key")
        if not key and "path" in entry and "size" in entry and "mtime_ns" in entry:
            key = cache_key(entry["path"], entry["size"], entry["mtime_ns"])
        if key:
            cache[key] = entry
    return cache


def append_cache(cache_path, entry):
    """Дописать запись в JSONL-кеш и сбросить буфер (только главный поток)."""
    cache_path = os.fspath(cache_path)
    parent = os.path.dirname(os.path.abspath(cache_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(cache_path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()


def _as_int(value):
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _load_review_cache(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    signatures = data.get("signatures")
    if not isinstance(signatures, dict):
        return {}
    cache = {}
    for signature, entry in signatures.items():
        if not isinstance(signature, str) or not isinstance(entry, dict):
            continue
        groups = entry.get("groups")
        if isinstance(groups, list):
            cache[signature] = {"groups": groups}
    return cache


def _save_review_cache(path, cache):
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = path + ".tmp"
    payload = {"signatures": cache}
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_path, path)
    except (OSError, TypeError, ValueError):
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def _prepare_cached(path, image_size):
    _jpeg, image_hash = prepare_image_bytes(path, image_size)
    return image_hash


def _prepare_and_analyze(path, image_size, analyze_fn):
    jpeg, image_hash = prepare_image_bytes(path, image_size)
    result = analyze_fn(jpeg, path)
    return image_hash, result


def _build_record(info, analysis, image_hash):
    record = dict(analysis)
    record["path"] = info["path"]
    record["basename"] = os.path.basename(info["path"])
    record["taken_at"] = info["taken_at"]
    record["time_source"] = info["time_source"]
    record["dhash"] = image_hash
    return record


def build_album(
    photos_folder,
    count=15,
    output_dir=None,
    model=DEFAULT_MODEL,
    base_url=None,
    api_key=None,
    workers=6,
    image_size=768,
    series_span=120,
    hash_dist=10,
    refresh=False,
    limit=None,
    analyze_fn=None,
    progress_callback=None,
    review_fn=None,
    max_review_passes=3,
):
    """Проанализировать фото, отобрать лучшие и записать результат."""
    started = time.monotonic()
    photos_folder = os.fspath(photos_folder)
    if not os.path.isdir(photos_folder):
        return {
            "error": "folder_not_found",
            "message": "Папка с фото не найдена: %s" % photos_folder,
        }

    if output_dir is None:
        output_dir = os.path.join(photos_folder, DEFAULT_OUTPUT_NAME)
    else:
        output_dir = os.fspath(output_dir)

    photos = collect_album_photos(photos_folder, exclude_dirs=[output_dir])
    if not photos:
        return {
            "error": "no_photos",
            "message": "В папке не найдено подходящих фото: %s" % photos_folder,
        }

    if limit is not None:
        limit = int(limit)
        if limit <= 0:
            return {
                "error": "no_photos",
                "message": "Пустая выборка фото (limit=%s)" % limit,
            }
        if limit < len(photos):
            total_photos = len(photos)
            photos = [
                photos[round(index * total_photos / limit)]
                for index in range(limit)
            ]

    real_mode = analyze_fn is None
    if analyze_fn is None:
        if api_key is None:
            try:
                api_key = resolve_api_key()
            except FatalVlmError as exc:
                return {"error": "no_api_key", "message": str(exc)}
        base_url = base_url or resolve_base_url()
        resolved_key = api_key
        resolved_base = base_url

        def analyze_fn(jpeg, path, _key=resolved_key, _base=resolved_base):
            return call_vlm(
                jpeg, api_key=_key, base_url=_base, model=model
            )

    semantic_enabled = False
    if real_mode:
        if review_fn is None:
            resolved_key = api_key
            resolved_base = base_url

            def review_fn(
                jpegs, tile_meta, _key=resolved_key, _base=resolved_base
            ):
                return call_vlm_review(
                    jpegs,
                    tile_meta=tile_meta,
                    api_key=_key,
                    base_url=_base,
                    model=model,
                )
        semantic_enabled = True
    elif review_fn is not None:
        semantic_enabled = True

    os.makedirs(output_dir, exist_ok=True)
    review_cache_path = os.path.join(output_dir, REVIEW_CACHE_FILE)
    review_cache = (
        _load_review_cache(review_cache_path) if semantic_enabled else {}
    )
    header = {
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "image_size": image_size,
    }
    cache_path = os.path.join(output_dir, CACHE_FILE)
    loaded_cache = load_cache(cache_path, header)
    cache = {} if refresh else loaded_cache

    tasks = []
    for path in photos:
        stat = os.stat(path)
        size = stat.st_size
        mtime_ns = stat.st_mtime_ns
        key = cache_key(path, size, mtime_ns)
        exif_time = read_exif_time(path)
        if exif_time is not None:
            taken_at = exif_time
            time_source = "exif"
        else:
            taken_at = stat.st_mtime
            time_source = "mtime"
        cached_entry = None if refresh else cache.get(key)
        is_cached = (
            isinstance(cached_entry, dict)
            and isinstance(cached_entry.get("analysis"), dict)
        )
        info = {
            "path": path,
            "size": size,
            "mtime_ns": mtime_ns,
            "key": key,
            "taken_at": taken_at,
            "time_source": time_source,
            "cached": is_cached,
        }
        if is_cached:
            info["cached_analysis"] = cached_entry["analysis"]
        tasks.append(info)

    total = len(tasks)
    max_workers = max(1, int(workers or 1))
    executor = ThreadPoolExecutor(max_workers=max_workers)
    pending = {}
    next_index = 0

    def submit_next():
        nonlocal next_index
        if next_index >= len(tasks):
            return
        info = tasks[next_index]
        next_index += 1
        if info["cached"]:
            future = executor.submit(
                _prepare_cached, info["path"], image_size
            )
        else:
            future = executor.submit(
                _prepare_and_analyze,
                info["path"],
                image_size,
                analyze_fn,
            )
        pending[future] = info

    for _ in range(min(max_workers, total)):
        submit_next()

    records = []
    analyzed_count = 0
    cached_count = 0
    failed_count = 0
    tokens_prompt = 0
    tokens_completion = 0
    consecutive_failures = 0
    last_photo_error = None
    warnings = []
    done_count = 0
    stop_error = None
    interrupted_error = None
    stop = False

    def consume(future, info):
        nonlocal analyzed_count, cached_count, failed_count
        nonlocal tokens_prompt, tokens_completion, consecutive_failures
        nonlocal last_photo_error
        try:
            if info["cached"]:
                image_hash = future.result()
                cached_count += 1
                consecutive_failures = 0
                records.append(
                    _build_record(info, info["cached_analysis"], image_hash)
                )
            else:
                image_hash, result = future.result()
                if not isinstance(result, dict) or not isinstance(
                    result.get("analysis"), dict
                ):
                    raise VlmError("Некорректный результат анализа")
                analysis = result["analysis"]
                usage = result.get("usage") or {}
                prompt_tokens = _as_int(usage.get("prompt_tokens"))
                completion_tokens = _as_int(usage.get("completion_tokens"))
                entry = {
                    "key": info["key"],
                    "path": info["path"],
                    "size": info["size"],
                    "mtime_ns": info["mtime_ns"],
                    "analysis": analysis,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    },
                }
                try:
                    append_cache(cache_path, entry)
                except OSError as exc:
                    warning = "не удалось записать кеш: %s" % (
                        str(exc) or exc.__class__.__name__
                    )
                    if warning not in warnings:
                        warnings.append(warning)
                analyzed_count += 1
                tokens_prompt += prompt_tokens
                tokens_completion += completion_tokens
                consecutive_failures = 0
                records.append(_build_record(info, analysis, image_hash))
            return "ok", None
        except FatalVlmError as exc:
            return "fatal", str(exc)
        except KeyboardInterrupt:
            if not future.done():
                return "retry", None
            return "interrupted", "Прогон прерван пользователем"
        except Exception as exc:
            failed_count += 1
            consecutive_failures += 1
            last_photo_error = str(exc) or exc.__class__.__name__
            return "error", None

    try:
        while pending and not stop:
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for future in done:
                info = pending.pop(future)
                status, message = consume(future, info)
                if status == "retry":
                    pending[future] = info
                    if not stop:
                        stop = True
                        interrupted_error = {
                            "error": "interrupted",
                            "message": "Прогон прерван пользователем",
                        }
                    continue
                if not stop:
                    if status == "fatal":
                        stop = True
                        stop_error = {"error": "fatal", "message": message}
                    elif status == "interrupted":
                        stop = True
                        interrupted_error = {
                            "error": "interrupted",
                            "message": message,
                        }
                    elif (
                        status == "error"
                        and consecutive_failures >= _MAX_CONSECUTIVE_FAILURES
                    ):
                        stop = True
                        message = (
                            "%d ошибок анализа фото подряд — "
                            "прогон остановлен"
                        ) % _MAX_CONSECUTIVE_FAILURES
                        if last_photo_error:
                            message += (
                                ". Последняя ошибка: %s" % last_photo_error
                            )
                        stop_error = {
                            "error": "too_many_failures",
                            "message": message,
                        }
                done_count += 1
                if progress_callback is not None:
                    progress_callback(done_count, total)
                if not stop:
                    submit_next()
    except KeyboardInterrupt:
        interrupted_error = {
            "error": "interrupted",
            "message": "Прогон прерван пользователем",
        }
        stop = True
    finally:
        for future in list(pending):
            future.cancel()
        for future in list(pending):
            info = pending.pop(future)
            if future.cancelled():
                continue
            while True:
                status, _message = consume(future, info)
                if status == "retry":
                    continue
                done_count += 1
                if progress_callback is not None:
                    progress_callback(done_count, total)
                break
        executor.shutdown(wait=True, cancel_futures=True)

    if interrupted_error is not None:
        return interrupted_error
    if stop_error is not None:
        return stop_error

    if not records and failed_count > 0:
        message = "Не удалось проанализировать ни одного фото."
        if last_photo_error:
            message += " Последняя ошибка: %s" % last_photo_error
        return {"error": "too_many_failures", "message": message}

    time_reliable = True
    if records:
        exif_count = sum(
            1 for record in records if record.get("time_source") == "exif"
        )
        exif_ratio = exif_count / float(len(records))
        if exif_ratio < 0.8:
            time_reliable = False
            missing_percent = int(round((1.0 - exif_ratio) * 100))
            warnings.append(
                "у %d%% фото нет EXIF-времени — штрафы по времени отключены"
                % missing_percent
            )

    for record in records:
        record["score"] = score_photo(record)

    groups = series_cluster(records, series_span, hash_dist)
    cluster_sizes = {}
    for series_id, group in enumerate(groups):
        for record in group:
            record["series_id"] = series_id
        size = len(group)
        cluster_sizes[size] = cluster_sizes.get(size, 0) + 1

    max_passes = max(0, int(max_review_passes or 0))
    suppressed_paths = set()
    semantic_groups = []
    selection = None
    for iteration in range(max_passes + 1):
        active = [
            record
            for record in records
            if record["path"] not in suppressed_paths
        ]
        selection = select_best(
            active, count=count, time_reliable=time_reliable
        )
        if not semantic_enabled or iteration >= max_passes:
            break
        candidates = list(selection["selected"]) + list(selection["reserve"])
        if len(candidates) < 2:
            break
        signature = review_signature(
            candidates,
            model,
            REVIEW_PROMPT_VERSION,
            image_size=REVIEW_IMAGE_SIZE,
        )
        cached_entry = None if refresh else review_cache.get(signature)
        if cached_entry is not None:
            review_groups = list(cached_entry.get("groups") or [])
        else:
            try:
                jpegs = build_review_images(candidates)
                meta = tile_metadata(candidates)
                review_result = review_fn(jpegs, meta)
                if not isinstance(review_result, dict):
                    raise VlmError(
                        "Некорректный результат семантического ревью"
                    )
                review_groups = review_result.get("groups")
                if not isinstance(review_groups, list):
                    raise VlmError(
                        "Некорректный список групп семантического ревью"
                    )
                usage = review_result.get("usage") or {}
                tokens_prompt += _as_int(usage.get("prompt_tokens"))
                tokens_completion += _as_int(usage.get("completion_tokens"))
            except FatalVlmError as exc:
                return {"error": "fatal", "message": str(exc)}
            except (VlmError, OSError) as exc:
                message = str(exc) or exc.__class__.__name__
                warnings.append(
                    "семантическое ревью недоступно: %s" % message
                )
                break
            review_cache[signature] = {"groups": review_groups}
            try:
                _save_review_cache(review_cache_path, review_cache)
            except (OSError, TypeError, ValueError) as exc:
                warning = "не удалось записать кеш ревью: %s" % (
                    str(exc) or exc.__class__.__name__
                )
                if warning not in warnings:
                    warnings.append(warning)
        resolved = resolve_duplicate_groups(candidates, review_groups)
        if not resolved["suppressed"]:
            break
        for group in resolved["groups"]:
            kept_base = os.path.basename(group["kept"])
            suppressed_bases = ", ".join(
                os.path.basename(path) for path in group["suppressed"]
            )
            line = "семантический дубль: оставлен %s вместо %s" % (
                kept_base,
                suppressed_bases,
            )
            if group.get("reason"):
                line += " (%s)" % group["reason"]
            warnings.append(line)
        semantic_groups.extend(resolved["groups"])
        suppressed_paths.update(resolved["suppressed"])

    selected = selection["selected"]
    reserve = selection["reserve"]
    reasons = selection["reasons"]
    warnings.extend(selection["warnings"])

    for photo in selected:
        photo["basename"] = os.path.basename(photo["path"])
        photo["reason"] = reasons[photo["path"]]
    for photo in reserve:
        photo["basename"] = os.path.basename(photo["path"])

    if records:
        times = [record["taken_at"] for record in records]
        time_range = (
            datetime.fromtimestamp(min(times)).strftime("%H:%M"),
            datetime.fromtimestamp(max(times)).strftime("%H:%M"),
        )
    else:
        time_range = None

    elapsed = time.monotonic() - started
    tokens = {"prompt": tokens_prompt, "completion": tokens_completion}
    cost = estimate_cost(model, tokens_prompt, tokens_completion)
    report_meta = {
        "total": total,
        "analyzed": analyzed_count,
        "cached": cached_count,
        "failed": failed_count,
        "elapsed": elapsed,
        "tokens": tokens,
        "cost": cost,
        "warnings": warnings,
        "cluster_sizes": cluster_sizes,
        "time_range": time_range,
        "model": model,
        "output_dir": output_dir,
    }
    write_result = write_outputs(
        output_dir, selected, reserve, report_meta
    )
    return {
        "selected": selected,
        "reserve": reserve,
        "output_folder": write_result["output_folder"],
        "copied": write_result["copied"],
        "total": total,
        "analyzed": analyzed_count,
        "cached": cached_count,
        "failed": failed_count,
        "tokens": tokens,
        "cost": cost,
        "elapsed": elapsed,
        "warnings": warnings,
        "clusters": cluster_sizes,
        "time_range": time_range,
        "semantic_groups": semantic_groups,
    }
