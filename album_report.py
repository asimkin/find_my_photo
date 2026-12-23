"""Вывод результата Find My Album: копии, манифест, отчёт и HTML-галерея."""

import html
import json
import os
import shutil
import urllib.parse
from datetime import datetime

from album_vlm import MODEL_PRICES

MANIFEST_NAME = "album_manifest.json"
REPORT_NAME = "report.md"
HTML_NAME = "album.html"


def estimate_cost(model, prompt_tokens, completion_tokens):
    """Оценить стоимость запроса в долларах по прайсу модели или вернуть None."""
    prices = MODEL_PRICES.get(model)
    if prices is None:
        return None
    prompt_price, completion_price = prices
    return (
        float(prompt_tokens or 0) * prompt_price
        + float(completion_tokens or 0) * completion_price
    ) / 1000000.0


def _sorted_by_time(photos):
    return sorted(
        photos,
        key=lambda p: (
            float(p.get("taken_at") or 0),
            str(p.get("path") or p.get("basename") or ""),
        ),
    )


def _photo_basename(photo):
    basename = photo.get("basename")
    if not basename:
        basename = os.path.basename(str(photo.get("path") or ""))
    return str(basename)


def _unique_names(photos, prefix="", reserved=()):
    """Вернуть имена копий без нумерации, разводя одинаковые basename суффиксами.

    Уникальность проверяется без учёта регистра: на NTFS (/mnt/c) имена,
    отличающиеся только регистром, — это один и тот же файл.
    """
    used = set()
    used_lower = {name.lower() for name in reserved}
    names = []
    for photo in photos:
        basename = _photo_basename(photo)
        candidate = basename
        if candidate.lower() in used_lower:
            stem, ext = os.path.splitext(basename)
            counter = 2
            while True:
                candidate = "%s_%d%s" % (stem, counter, ext)
                if candidate.lower() not in used_lower:
                    break
                counter += 1
        used.add(candidate)
        used_lower.add(candidate.lower())
        names.append(prefix + candidate)
    return names


def _output_names(selected):
    """Вернуть имена копий (оригинальные basename) в хронологическом порядке."""
    ordered = _sorted_by_time(list(selected or []))
    return ordered, _unique_names(ordered, reserved=("reserve",))


def _reserve_names(reserve):
    """Вернуть относительные имена копий запасных: reserve/<basename>."""
    reserve = list(reserve or [])
    return _unique_names(reserve, prefix="reserve/")


def _basename_only(name):
    text = str(name).replace("\\", "/")
    base = text.rsplit("/", 1)[-1]
    if base in ("", ".", ".."):
        return None
    return base


def _safe_manifest_path(name):
    """Оставить только безопасный относительный путь: файл или reserve/файл."""
    text = str(name).replace("\\", "/")
    parts = text.split("/")
    if len(parts) == 1:
        base = _basename_only(parts[0])
        return base
    if len(parts) == 2 and parts[0] == "reserve":
        base = _basename_only(parts[1])
        if base is not None:
            return "reserve/" + base
    return None


def _load_manifest(output_dir):
    path = os.path.join(output_dir, MANIFEST_NAME)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError, TypeError):
        return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, str)]


def _remove_manifest_files(output_dir, manifest):
    for name in manifest:
        relative = _safe_manifest_path(name)
        if relative is None:
            continue
        full = os.path.join(output_dir, *relative.split("/"))
        if os.path.isfile(full) or os.path.islink(full):
            try:
                os.remove(full)
            except FileNotFoundError:
                pass


def _fmt_time(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, str):
        return value
    try:
        return datetime.fromtimestamp(float(value)).strftime("%H:%M")
    except (TypeError, ValueError, OSError, OverflowError):
        return "—"


def _md_cell(value):
    if value is None:
        return ""
    text = str(value)
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|")


def _plural_photos(count):
    n = abs(int(count))
    if n % 10 == 1 and n % 100 != 11:
        return "кадр"
    if 2 <= n % 10 <= 4 and not (12 <= n % 100 <= 14):
        return "кадра"
    return "кадров"


def _format_cost(cost):
    if cost is None:
        return "—"
    if isinstance(cost, str):
        return cost
    try:
        return "$%.4f" % float(cost)
    except (TypeError, ValueError):
        return "—"


def _format_elapsed(elapsed):
    try:
        return "%.2f" % float(elapsed)
    except (TypeError, ValueError):
        return "—"


def render_report_md(selected, report_meta):
    """Сформировать содержимое report.md (чистая функция, без I/O)."""
    selected = list(selected or [])
    meta = report_meta or {}
    ordered, names = _output_names(selected)

    lines = ["# Подборка лучших фото", ""]
    if ordered:
        lines.append(
            "| № | файл | время | сцена | beauty | interest | подпись | причина |"
        )
        lines.append(
            "| ---: | --- | --- | --- | ---: | ---: | --- | --- |"
        )
        for index, (photo, name) in enumerate(zip(ordered, names), 1):
            lines.append(
                "| %d | %s | %s | %s | %s | %s | %s | %s |"
                % (
                    index,
                    _md_cell(name),
                    _md_cell(_fmt_time(photo.get("taken_at"))),
                    _md_cell(photo.get("scene", "")),
                    _md_cell(photo.get("beauty", "")),
                    _md_cell(photo.get("interest", "")),
                    _md_cell(photo.get("caption", "")),
                    _md_cell(photo.get("reason", "")),
                )
            )
    else:
        lines.append("Нет выбранных фото.")

    tokens = meta.get("tokens") or {}
    prompt_tokens = tokens.get("prompt", 0)
    completion_tokens = tokens.get("completion", 0)
    time_range = meta.get("time_range")
    if time_range:
        time_text = "%s–%s" % (time_range[0], time_range[1])
    else:
        time_text = "—"

    lines.extend(
        [
            "",
            "## Статистика",
            "",
            "- Всего фото: %s" % meta.get("total", 0),
            "- Проанализировано моделью: %s" % meta.get("analyzed", 0),
            "- Из кеша: %s" % meta.get("cached", 0),
            "- Ошибок анализа: %s" % meta.get("failed", 0),
            "- Время работы: %s с" % _format_elapsed(meta.get("elapsed")),
            "- Модель: %s" % (meta.get("model") or "—"),
            "- Диапазон времени: %s" % time_text,
            "- Токены: вход %s, выход %s" % (prompt_tokens, completion_tokens),
            "- Оценка стоимости: %s" % _format_cost(meta.get("cost")),
            "",
            "## Распределение серий",
            "",
        ]
    )
    cluster_sizes = meta.get("cluster_sizes") or {}
    if cluster_sizes:
        for size in sorted(cluster_sizes, key=int):
            count = cluster_sizes[size]
            lines.append(
                "- %d %s: %s" % (int(size), _plural_photos(size), count)
            )
    else:
        lines.append("Нет данных о сериях.")

    lines.extend(["", "## Предупреждения", ""])
    warnings = meta.get("warnings") or []
    if warnings:
        for warning in warnings:
            lines.append("- %s" % warning)
    else:
        lines.append("Предупреждений нет.")

    lines.extend(
        [
            "",
            "Оценка модели, причина — алгоритм отбора.",
            "",
        ]
    )
    return "\n".join(lines)


_CSS = """
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
  background: #141414;
  color: #f2f2f2;
}
.page { max-width: 1400px; margin: 0 auto; padding: 24px; }
h1 { margin: 0 0 8px; font-size: 1.8rem; }
h2 { margin: 32px 0 12px; font-size: 1.3rem; }
.summary {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 18px;
  color: #b8b8b8;
  font-size: 0.9rem;
  margin-bottom: 8px;
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 16px;
}
.card {
  margin: 0;
  background: #1f1f1f;
  border-radius: 10px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}
.card img {
  display: block;
  width: 100%;
  height: 220px;
  object-fit: contain;
  background: #0c0c0c;
}
.card figcaption {
  padding: 10px 12px 12px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.caption { font-weight: 600; }
.meta, .reason { color: #b8b8b8; font-size: 0.85rem; }
.note { color: #9a9a9a; font-size: 0.85rem; margin-top: 24px; }
.warnings { color: #e7b96b; font-size: 0.9rem; }
""".strip()


def _esc(value):
    return html.escape(str(value if value is not None else ""), quote=True)


def _card_html(photo, show_reason, src_name=None):
    basename = _photo_basename(photo)
    link_name = src_name if src_name is not None else basename
    src = _esc(urllib.parse.quote(link_name))
    caption = _esc(photo.get("caption", ""))
    alt = caption if caption else _esc(basename)
    scene = _esc(photo.get("scene", ""))
    time_text = _esc(_fmt_time(photo.get("taken_at")))
    beauty = _esc(photo.get("beauty", ""))
    interest = _esc(photo.get("interest", ""))
    parts = [
        '<figure class="card">',
        '<img src="%s" alt="%s" loading="lazy">' % (src, alt),
        "<figcaption>",
        '<div class="caption">%s</div>' % caption,
        '<div class="meta">%s · %s · beauty %s · interest %s</div>'
        % (scene, time_text, beauty, interest),
    ]
    reason = photo.get("reason") if show_reason else None
    if reason:
        parts.append('<div class="reason">Причина: %s</div>' % _esc(reason))
    parts.extend(["</figcaption>", "</figure>"])
    return "\n".join(parts)


def render_html(selected, reserve, report_meta):
    """Сформировать офлайн-галерею album.html (чистая функция, без I/O)."""
    selected = list(selected or [])
    reserve = list(reserve or [])
    meta = report_meta or {}

    parts = [
        "<!DOCTYPE html>",
        '<html lang="ru">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Find My Album — подборка фото</title>",
        "<style>",
        _CSS,
        "</style>",
        "</head>",
        "<body>",
        '<main class="page">',
        "<h1>Подборка фото</h1>",
    ]

    summary_bits = []
    if meta.get("time_range"):
        summary_bits.append(
            "Время: %s–%s"
            % (_esc(meta["time_range"][0]), _esc(meta["time_range"][1]))
        )
    if meta.get("model"):
        summary_bits.append("Модель: %s" % _esc(meta["model"]))
    if meta.get("total") is not None:
        summary_bits.append("Всего фото: %s" % _esc(meta["total"]))
    if summary_bits:
        parts.append(
            '<div class="summary">%s</div>'
            % "".join("<span>%s</span>" % bit for bit in summary_bits)
        )

    warnings = meta.get("warnings") or []
    if warnings:
        items = "".join("<li>%s</li>" % _esc(w) for w in warnings)
        parts.append('<ul class="warnings">%s</ul>' % items)

    parts.append("<h2>Выбранные фото (%d)</h2>" % len(selected))
    if selected:
        parts.append('<div class="grid">')
        ordered, selected_names = _output_names(selected)
        for photo, selected_name in zip(ordered, selected_names):
            parts.append(
                _card_html(photo, show_reason=True, src_name=selected_name)
            )
        parts.append("</div>")
    else:
        parts.append("<p>Нет выбранных фото.</p>")

    if reserve:
        parts.append("<h2>Запасные (%d)</h2>" % len(reserve))
        parts.append('<div class="grid">')
        reserve_names = _reserve_names(reserve)
        for photo, reserve_name in zip(reserve, reserve_names):
            parts.append(
                _card_html(photo, show_reason=False, src_name=reserve_name)
            )
        parts.append("</div>")

    parts.extend(
        [
            '<p class="note">Оценка модели, причина — алгоритм отбора</p>',
            "</main>",
            "</body>",
            "</html>",
            "",
        ]
    )
    return "\n".join(parts)


def _warn_copy_failure(warnings, photo, exc):
    warnings.append(
        "не удалось скопировать %s: %s"
        % (_photo_basename(photo), str(exc) or exc.__class__.__name__)
    )


def _copy_batch(output_dir, photos, name_fn, warnings, subdir=None):
    """Скопировать фото под финальными именами, пропуская недоступные.

    Возвращает (список успешно скопированных фото, список их имён).
    """
    if subdir:
        os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
    dest_dir = (
        os.path.join(output_dir, subdir) if subdir else output_dir
    )
    staged = []
    for index, photo in enumerate(list(photos or [])):
        source = os.fspath(photo["path"])
        tmp = os.path.join(
            dest_dir, ".album_tmp_%d_%d" % (os.getpid(), index)
        )
        try:
            shutil.copy2(source, tmp)
        except OSError as exc:
            _warn_copy_failure(warnings, photo, exc)
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            continue
        staged.append((photo, tmp))

    while staged:
        names = list(name_fn([photo for photo, _tmp in staged]))
        renamed = []
        failed_at = None
        for index, ((photo, tmp), name) in enumerate(zip(staged, names)):
            destination = os.path.join(output_dir, *name.split("/"))
            try:
                os.replace(tmp, destination)
            except OSError as exc:
                _warn_copy_failure(warnings, photo, exc)
                failed_at = index
                break
            renamed.append((tmp, destination))
        if failed_at is None:
            return [photo for photo, _tmp in staged], names
        for tmp, destination in renamed:
            try:
                os.replace(destination, tmp)
            except OSError:
                pass
        _photo, tmp = staged.pop(failed_at)
        try:
            os.remove(tmp)
        except OSError:
            pass
    return [], []


def write_outputs(output_dir, selected, reserve, report_meta):
    """Скопировать отобранные фото, обновить манифест и записать отчёт и HTML."""
    output_dir = os.fspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    selected = list(selected or [])
    reserve = list(reserve or [])

    manifest = _load_manifest(output_dir)
    _remove_manifest_files(output_dir, manifest)

    meta = dict(report_meta or {})
    if not meta.get("output_dir"):
        meta["output_dir"] = output_dir
    warnings = meta.get("warnings")
    if not isinstance(warnings, list):
        warnings = []
    meta["warnings"] = warnings

    selected_ordered, _names = _output_names(selected)
    ordered, copied_names = _copy_batch(
        output_dir,
        selected_ordered,
        lambda photos: _output_names(photos)[1],
        warnings,
    )
    reserve, reserve_names = _copy_batch(
        output_dir, reserve, _reserve_names, warnings, subdir="reserve"
    )
    manifest_entries = list(copied_names) + list(reserve_names)

    with open(
        os.path.join(output_dir, MANIFEST_NAME),
        "w",
        encoding="utf-8",
        newline="\n",
    ) as fh:
        json.dump(manifest_entries, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    with open(
        os.path.join(output_dir, REPORT_NAME),
        "w",
        encoding="utf-8",
        newline="\n",
    ) as fh:
        fh.write(render_report_md(ordered, meta))

    with open(
        os.path.join(output_dir, HTML_NAME),
        "w",
        encoding="utf-8",
        newline="\n",
    ) as fh:
        fh.write(render_html(ordered, reserve, meta))

    return {
        "output_folder": output_dir,
        "copied": len(copied_names),
        "manifest": manifest_entries,
    }
