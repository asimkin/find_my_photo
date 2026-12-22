"""Семантическая дедупликация подборки: контактный лист и разрешение групп."""

import hashlib
import io
import json
import math
import os
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont, ImageOps

REVIEW_TILE = 288
REVIEW_COLS = 5

_BACKGROUND = (235, 235, 235)
_THUMB_MARGIN = 16


def _load_font(size=40):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_review_sheet(photos, tile=REVIEW_TILE, cols=REVIEW_COLS):
    """Собрать контактный лист с пронумерованными плитками в JPEG-байты."""
    photos = list(photos)
    tile = max(1, int(tile))
    cols = max(1, int(cols))
    count = len(photos)
    rows = max(1, int(math.ceil(count / float(cols)))) if count else 1
    sheet = Image.new("RGB", (cols * tile, rows * tile), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = _load_font(40)
    inner = max(1, tile - _THUMB_MARGIN)

    for index, photo in enumerate(photos):
        path = photo["path"]
        with Image.open(path) as img:
            fixed = ImageOps.exif_transpose(img)
            rgb = fixed.convert("RGB")
        rgb.thumbnail((inner, inner))
        col = index % cols
        row = index // cols
        offset_x = col * tile + (tile - rgb.width) // 2
        offset_y = row * tile + (tile - rgb.height) // 2
        sheet.paste(rgb, (offset_x, offset_y))

        label = str(index + 1)
        text_x = col * tile + 6
        text_y = row * tile + 4
        try:
            bbox = draw.textbbox((text_x, text_y), label, font=font)
        except Exception:
            bbox = (text_x, text_y, text_x + tile // 2, text_y + tile // 4)
        draw.rectangle(
            (bbox[0] - 4, bbox[1] - 3, bbox[2] + 4, bbox[3] + 3),
            fill=(0, 0, 0),
        )
        draw.text((text_x, text_y), label, font=font, fill=(255, 255, 255))

    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=82)
    return buf.getvalue()


def tile_metadata(photos):
    """Текстовое описание плиток для промпта ревью."""
    lines = []
    for index, photo in enumerate(photos, 1):
        taken_at = photo.get("taken_at")
        if taken_at is None:
            time_text = "--:--"
        else:
            try:
                time_text = datetime.fromtimestamp(taken_at).strftime("%H:%M")
            except (TypeError, ValueError, OSError, OverflowError):
                time_text = "--:--"
        scene = photo.get("scene") or "other"
        basename = os.path.basename(str(photo.get("path") or ""))
        caption = photo.get("caption") or ""
        beauty = photo.get("beauty", 0)
        interest = photo.get("interest", 0)
        lines.append(
            "%d. %s, %s, %s, «%s» (b=%s, i=%s)"
            % (index, time_text, scene, basename, caption, beauty, interest)
        )
    return "\n".join(lines)


def review_signature(photos, model, prompt_version):
    """Детерминированная подпись набора кандидатов для кеша ревью."""
    files = []
    for photo in photos:
        path = os.path.abspath(os.fspath(photo["path"]))
        try:
            stat = os.stat(path)
            size = stat.st_size
            mtime_ns = stat.st_mtime_ns
        except OSError:
            size = 0
            mtime_ns = 0
        files.append([path, size, mtime_ns])
    payload = {
        "photos": files,
        "model": model,
        "prompt_version": prompt_version,
        "tile": REVIEW_TILE,
    }
    text = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clean_indices(raw, total):
    if not isinstance(raw, (list, tuple)):
        return []
    cleaned = []
    for value in raw:
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        if value < 1 or value > total:
            continue
        index = value - 1
        if index not in cleaned:
            cleaned.append(index)
    return cleaned


def _photo_key(photo):
    score = photo.get("score", 0.0)
    if score is None:
        score = 0.0
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = 0.0
    taken_at = photo.get("taken_at", 0.0)
    if taken_at is None:
        taken_at = 0.0
    try:
        taken_at = float(taken_at)
    except (TypeError, ValueError):
        taken_at = 0.0
    return (score, taken_at, photo["path"])


def resolve_duplicate_groups(photos, groups):
    """Разрешить группы дублей: объединить пересечения, выбрать лучшего."""
    photos = list(photos)
    total = len(photos)
    parent = list(range(total))

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    valid_groups = []
    raw_groups = groups if isinstance(groups, (list, tuple)) else []
    for group in raw_groups:
        if not isinstance(group, dict):
            continue
        indices = _clean_indices(group.get("indices"), total)
        if len(indices) < 2:
            continue
        first = indices[0]
        for other in indices[1:]:
            union(first, other)
        reason = group.get("reason")
        if not isinstance(reason, str):
            reason = ""
        reason = reason.strip()
        valid_groups.append((indices, reason))

    clusters = {}
    for index in range(total):
        root = find(index)
        clusters.setdefault(root, []).append(index)

    reasons_by_root = {}
    for indices, reason in valid_groups:
        root = find(indices[0])
        bucket = reasons_by_root.setdefault(root, [])
        if reason and reason not in bucket:
            bucket.append(reason)

    ordered_roots = sorted(
        (root for root in clusters if len(clusters[root]) >= 2),
        key=lambda root: min(clusters[root]),
    )
    suppressed_all = []
    kept_all = []
    group_results = []
    for root in ordered_roots:
        members = clusters[root]
        members.sort()
        best = max(members, key=lambda index: _photo_key(photos[index]))
        kept_path = photos[best]["path"]
        suppressed_paths = [
            photos[index]["path"]
            for index in members
            if index != best
        ]
        reason = "; ".join(reasons_by_root.get(root, []))
        suppressed_all.extend(suppressed_paths)
        kept_all.append(kept_path)
        group_results.append(
            {
                "kept": kept_path,
                "suppressed": suppressed_paths,
                "reason": reason,
            }
        )

    return {
        "suppressed": suppressed_all,
        "kept": kept_all,
        "groups": group_results,
    }
