#!/usr/bin/env python3
"""Сжатие JPEG-фото до целевого размера с сохранением разрешения и метаданных."""

import io
import os

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg"}
BYTES_PER_MB = 1024 * 1024
DEFAULT_MAX_SIZE_MB = 5
DEFAULT_MIN_QUALITY = 40
DEFAULT_MAX_QUALITY = 93
DEFAULT_SCALE_STEP = 0.9


class CompressError(Exception):
    """Ошибка чтения/сжатия фото или параметров."""


def _encode(work, quality, exif, icc):
    buf = io.BytesIO()
    kwargs = {"format": "JPEG", "quality": quality, "optimize": True, "progressive": True}
    if exif:
        kwargs["exif"] = exif
    if icc:
        kwargs["icc_profile"] = icc
    try:
        work.save(buf, **kwargs)
    except (OSError, ValueError) as exc:
        raise CompressError("Не удалось сохранить JPEG: %s" % exc)
    return buf.getvalue()


def compress_jpeg(path, max_size_bytes, min_quality=DEFAULT_MIN_QUALITY,
                  max_quality=DEFAULT_MAX_QUALITY):
    """Пересжать один JPEG на месте так, чтобы файл занимал <= max_size_bytes.

    Сначала подбирается максимальное качество JPEG в [min_quality, max_quality],
    укладывающееся в лимит при исходном разрешении. Если даже min_quality не
    помещается, разрешение уменьшается на DEFAULT_SCALE_STEP до тех пор, пока
    файл не влезет. EXIF и ICC-профиль сохраняются.
    """
    if max_size_bytes <= 0:
        raise CompressError("Целевой размер должен быть больше нуля")
    if not (1 <= min_quality <= max_quality <= 100):
        raise CompressError("Качество должно быть в диапазоне 1..100 и min <= max")
    try:
        old_size = os.path.getsize(path)
    except OSError as exc:
        raise CompressError(str(exc))

    if old_size <= max_size_bytes:
        return {
            "path": path,
            "skipped": True,
            "old_size": old_size,
            "new_size": old_size,
            "quality": None,
            "scale": 1.0,
            "width": None,
            "height": None,
        }

    try:
        im = Image.open(path)
        im.load()
    except Exception as exc:
        raise CompressError("Не удалось прочитать изображение: %s" % exc)

    if im.mode not in ("RGB", "L", "CMYK"):
        im = im.convert("RGB")
    exif = im.info.get("exif")
    icc = im.info.get("icc_profile")
    scale = 1.0
    final = None
    while True:
        if scale < 1.0:
            width = int(im.width * scale)
            height = int(im.height * scale)
            if width < 16 or height < 16:
                raise CompressError("Не удалось уложиться в целевой размер")
            work = im.resize((width, height), Image.LANCZOS)
        else:
            work = im
        lo, hi = min_quality, max_quality
        best = None
        while lo <= hi:
            quality = (lo + hi) // 2
            data = _encode(work, quality, exif, icc)
            if len(data) <= max_size_bytes:
                best = (quality, data)
                lo = quality + 1
            else:
                hi = quality - 1
        if best is not None:
            final = best + (work.size,)
            break
        scale *= DEFAULT_SCALE_STEP

    quality, data, size = final
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise CompressError(str(exc))

    return {
        "path": path,
        "skipped": False,
        "old_size": old_size,
        "new_size": len(data),
        "quality": quality,
        "scale": round(scale, 4),
        "width": size[0],
        "height": size[1],
    }


def collect_jpegs(folder):
    """Рекурсивно собрать JPEG-файлы папки в детерминированном порядке."""
    found = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                found.append(os.path.join(root, name))
    return found


def compress_folder(folder, max_size_mb=DEFAULT_MAX_SIZE_MB,
                    min_quality=DEFAULT_MIN_QUALITY,
                    max_quality=DEFAULT_MAX_QUALITY):
    """Пересжать все JPEG в папке рекурсивно на месте.

    Ошибки отдельных файлов не прерывают обработку: они попадают в result["errors"].
    """
    if not os.path.isdir(folder):
        raise CompressError("Папка не найдена: %s" % folder)
    max_size_bytes = int(float(max_size_mb) * BYTES_PER_MB)
    if max_size_bytes <= 0:
        raise CompressError("Целевой размер должен быть больше нуля")

    files = collect_jpegs(folder)
    results = []
    errors = []
    total_before = 0
    total_after = 0
    for path in files:
        try:
            res = compress_jpeg(path, max_size_bytes, min_quality, max_quality)
        except CompressError as exc:
            errors.append({"path": path, "error": str(exc)})
            continue
        results.append(res)
        total_before += res["old_size"]
        total_after += res["new_size"]

    compressed = sum(1 for r in results if not r["skipped"])
    skipped = sum(1 for r in results if r["skipped"])
    return {
        "folder": folder,
        "files": results,
        "errors": errors,
        "compressed": compressed,
        "skipped": skipped,
        "failed": len(errors),
        "total_before": total_before,
        "total_after": total_after,
        "total": len(files),
    }
