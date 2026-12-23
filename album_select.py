"""Чистая логика отбора лучших фото (Find My Album): без I/O и сети."""

from PIL import Image

VALID_SCENES = (
    "stage",
    "people",
    "food",
    "interior",
    "exterior",
    "group",
    "detail",
    "other",
)

VALID_ISSUES = (
    "blur",
    "closed_eyes",
    "bad_crop",
    "overexposed",
    "underexposed",
    "noise",
    "obstruction",
)

ISSUE_PENALTIES = {
    "blur": 2.0,
    "closed_eyes": 1.5,
    "obstruction": 1.0,
    "bad_crop": 1.0,
    "overexposed": 1.0,
    "underexposed": 1.0,
    "noise": 0.5,
}

BAD_QUALITY_PENALTY = 4.0

_BEAUTY_WEIGHT = 0.55
_INTEREST_WEIGHT = 0.45
_CATEGORY_PENALTY = 1.5
_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


def score_photo(photo):
    """Итоговый балл фото: красота/интерес минус штрафы за качество и дефекты."""
    score = (
        _BEAUTY_WEIGHT * float(photo.get("beauty", 0))
        + _INTEREST_WEIGHT * float(photo.get("interest", 0))
    )
    if photo.get("quality") == "bad":
        score -= BAD_QUALITY_PENALTY
    for issue in photo.get("issues") or ():
        penalty = ISSUE_PENALTIES.get(issue)
        if penalty is not None:
            score -= penalty
    return score


def dhash64(image):
    """Difference hash 8x8 (64 бита) по горизонтальным соседям после resize 9x8."""
    gray = image.convert("L").resize((9, 8), _RESAMPLE)
    px = gray.load()
    bits = 0
    for y in range(8):
        for x in range(8):
            if px[x, y] > px[x + 1, y]:
                bits |= 1 << (y * 8 + x)
    return bits


def hamming64(a, b):
    """Расстояние Хэмминга между двумя 64-битными хэшами."""
    return bin(a ^ b).count("1")


def series_cluster(items, max_span_sec=120, max_hash_dist=10):
    """Разбить кадры на серии: якорь — первый кадр серии, без транзитивных цепочек."""
    ordered = sorted(items, key=lambda it: (it["taken_at"], it["path"]))
    groups = []
    current = []
    series_start = None
    anchor_hash = None
    for item in ordered:
        if (
            current
            and item["taken_at"] - series_start <= max_span_sec
            and hamming64(item["dhash"], anchor_hash) <= max_hash_dist
        ):
            current.append(item)
        else:
            if current:
                groups.append(current)
            current = [item]
            series_start = item["taken_at"]
            anchor_hash = item["dhash"]
    if current:
        groups.append(current)
    return groups


def _copy_photo(photo):
    copied = dict(photo)
    issues = copied.get("issues")
    if isinstance(issues, list):
        copied["issues"] = list(issues)
    return copied


def select_best(
    photos,
    count=15,
    min_category_score=5.0,
    time_reliable=True,
    reserve_n=10,
):
    """Жадный детерминированный отбор N лучших фото с покрытием сцен и времени."""
    photos = list(photos)
    warnings = []
    reasons = {}

    # 1. Лучший кадр каждой серии (тай-брейк: -score, taken_at, path).
    best_by_series = {}
    for photo in photos:
        score = score_photo(photo)
        key = (-score, photo["taken_at"], photo["path"])
        current = best_by_series.get(photo["series_id"])
        if current is None or key < current[0]:
            best_by_series[photo["series_id"]] = (key, photo, score)

    candidates = [
        {
            "photo": photo,
            "score": score,
            "taken_at": photo["taken_at"],
            "path": photo["path"],
            "scene": photo.get("scene", "other"),
            "quality": photo.get("quality", "ok"),
            "bucket": None,
        }
        for _key, photo, score in best_by_series.values()
    ]
    candidates.sort(key=lambda c: (c["taken_at"], c["path"]))

    # 2. Временные корзины по всему диапазону времени фото.
    if time_reliable and count > 0 and photos:
        t_min = min(p["taken_at"] for p in photos)
        t_max = max(p["taken_at"] for p in photos)
        span = t_max - t_min
        if span > 0:
            width = span / count
            for cand in candidates:
                bucket = int((cand["taken_at"] - t_min) / width)
                cand["bucket"] = min(count - 1, bucket)
        else:
            for cand in candidates:
                cand["bucket"] = 0

    selected = []
    scene_counts = {}
    bucket_counts = {}

    def add_selected(cand, reason):
        selected.append(cand)
        reasons[cand["path"]] = reason
        scene_counts[cand["scene"]] = scene_counts.get(cand["scene"], 0) + 1
        if cand["bucket"] is not None:
            b = cand["bucket"]
            bucket_counts[b] = bucket_counts.get(b, 0) + 1

    # 3. Охват категорий: по одному лучшему кадру сцены (scene != other).
    best_by_scene = {}
    for cand in candidates:
        if cand["scene"] == "other":
            continue
        if cand["quality"] == "bad":
            continue
        if cand["score"] < min_category_score:
            continue
        current = best_by_scene.get(cand["scene"])
        key = (-cand["score"], cand["taken_at"], cand["path"])
        if current is None or key < (
            -current["score"],
            current["taken_at"],
            current["path"],
        ):
            best_by_scene[cand["scene"]] = cand

    top_scenes = sorted(
        best_by_scene.items(), key=lambda item: (-item[1]["score"], item[0])
    )
    if count > 0:
        top_scenes = top_scenes[:count]
    else:
        top_scenes = []
    for scene, cand in top_scenes:
        add_selected(cand, "cat-first:%s" % scene)

    # 4. Добор до count.
    category_selected_ids = {id(cand) for _scene, cand in top_scenes}
    remaining = [c for c in candidates if id(c) not in category_selected_ids]
    used_bad_warning = False
    bucket_relax_warning = False
    while len(selected) < count and remaining:
        non_bad = [c for c in remaining if c["quality"] != "bad"]
        if non_bad:
            pool = non_bad
        else:
            pool = remaining
            if not used_bad_warning:
                warnings.append(
                    "недостаточно кадров качества не-bad: добавлены кадры bad"
                )
                used_bad_warning = True

        if time_reliable:
            eligible = [
                c
                for c in pool
                if c["bucket"] is None or bucket_counts.get(c["bucket"], 0) < 2
            ]
            if not eligible:
                eligible = pool
                if not bucket_relax_warning:
                    warnings.append(
                        "ослаблен потолок корзины: более 2 кадров в одном временном окне"
                    )
                    bucket_relax_warning = True
        else:
            eligible = pool

        def adjusted(cand):
            cat_pen = (
                _CATEGORY_PENALTY
                if scene_counts.get(cand["scene"], 0) >= 2
                else 0.0
            )
            time_pen = 0.0
            if time_reliable and cand["bucket"] is not None:
                bc = bucket_counts.get(cand["bucket"], 0)
                if bc == 1:
                    time_pen = 0.5
                elif bc >= 2:
                    time_pen = 2.0
            return cand["score"] - cat_pen - time_pen

        best = min(
            eligible,
            key=lambda c: (-adjusted(c), c["taken_at"], c["path"]),
        )

        penalty_names = []
        if scene_counts.get(best["scene"], 0) >= 2:
            penalty_names.append("cat>=2")
        if time_reliable and best["bucket"] is not None:
            bc = bucket_counts.get(best["bucket"], 0)
            if bc >= 2:
                penalty_names.append("bucket>=2")
            elif bc == 1:
                penalty_names.append("bucket=1")
        reason = "fill"
        if penalty_names:
            reason += "".join("+" + name for name in penalty_names)
        add_selected(best, reason)
        remaining = [c for c in remaining if c is not best]

    # 6. Предупреждение о нехватке уникальных серий.
    if len(best_by_series) < count:
        warnings.append(
            "мало уникальных серий: %d < %d" % (len(best_by_series), count)
        )

    # 5. Итоговый список — по хронологии; причины — только для выбранных.
    selected_photos = sorted(
        (c["photo"] for c in selected),
        key=lambda p: (p["taken_at"], p["path"]),
    )
    selected_ids = {id(c) for c in selected}
    reserve_pool = [
        c
        for c in candidates
        if id(c) not in selected_ids and c["quality"] != "bad"
    ]
    reserve_pool.sort(key=lambda c: (-c["score"], c["taken_at"], c["path"]))
    reserve_n = max(0, int(reserve_n))
    reserve_photos = [c["photo"] for c in reserve_pool[:reserve_n]]

    return {
        "selected": [_copy_photo(p) for p in selected_photos],
        "reserve": [_copy_photo(p) for p in reserve_photos],
        "reasons": reasons,
        "warnings": warnings,
    }
