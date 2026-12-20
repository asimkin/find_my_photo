#!/usr/bin/env python3
"""Отбор лучших фото с мероприятия из командной строки."""

import argparse
import os
import sys

from album_core import build_album
from album_vlm import DEFAULT_MODEL


NO_API_KEY_MESSAGE = (
    "Не задана переменная окружения LLM_PROXY_API_KEY. "
    "Запуск: secret exec -- ./run_album.sh <папка>"
)


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Отбирает лучшие фото с мероприятия в подборку по оценкам модели."
    )
    parser.add_argument(
        "photos",
        nargs="?",
        default=None,
        help="Папка с фотографиями (если не задана и запуск интерактивный — спросит)",
    )
    parser.add_argument(
        "--count", "-n", type=int, default=15,
        help="Сколько лучших фото отобрать (по умолчанию 15)",
    )
    parser.add_argument(
        "--output", "-o", dest="output_dir", default=None,
        help="Папка результата (по умолчанию album_picks/ внутри папки с фото)",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="Модель оценки (по умолчанию %s)" % DEFAULT_MODEL,
    )
    parser.add_argument(
        "--workers", "-w", type=int, default=6,
        help="Кол-во потоков анализа (по умолчанию 6)",
    )
    parser.add_argument(
        "--image-size", type=int, default=768,
        help="Длинная сторона фото для модели, px (по умолчанию 768)",
    )
    parser.add_argument(
        "--series-span", type=int, default=120,
        help="Окно серии похожих кадров, сек (по умолчанию 120)",
    )
    parser.add_argument(
        "--hash-dist", type=int, default=10,
        help="Порог dHash для одной серии (по умолчанию 10)",
    )
    parser.add_argument(
        "--refresh", action="store_true",
        help="Не использовать кеш analysis.jsonl",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Репрезентативная выборка: каждый len//k-й кадр",
    )
    return parser


def _validate_args(parser, args):
    if args.count < 1:
        parser.error("--count должен быть >= 1")
    if args.workers < 1:
        parser.error("--workers должен быть >= 1")
    if args.image_size < 1:
        parser.error("--image-size должен быть >= 1")
    if args.series_span < 0:
        parser.error("--series-span не может быть отрицательным")
    if args.hash_dist < 0:
        parser.error("--hash-dist не может быть отрицательным")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть >= 1")


def _pick_photos_folder():
    """Вернуть папку с фото: позиционный аргумент → tty-опрос → None."""
    if not sys.stdin.isatty():
        print("Укажи папку с фотографиями")
        return None
    while True:
        try:
            answer = input("Путь к папке с фото: ").strip()
        except EOFError:
            print("Ввод прерван")
            return None
        if not answer:
            print("Укажи папку с фотографиями")
            continue
        if os.path.isdir(answer):
            return answer
        print("Папка не найдена: %s" % answer)


def _make_progress():
    """Вернуть (callback, state) для tqdm, только если stderr — терминал."""
    if not sys.stderr.isatty():
        return None, None
    try:
        from tqdm import tqdm
    except ImportError:
        return None, None
    state = {"bar": None, "last": 0}

    def callback(done, total):
        bar = state["bar"]
        if bar is None:
            bar = tqdm(
                total=total,
                unit="фото",
                desc="Анализ",
                file=sys.stderr,
                dynamic_ncols=True,
            )
            state["bar"] = bar
        bar.update(done - state["last"])
        state["last"] = done

    return callback, state


def _close_progress(state):
    if not state:
        return
    bar = state.get("bar")
    if bar is not None:
        bar.close()
        state["bar"] = None


def _print_error(result):
    code = result.get("error")
    if code == "no_api_key":
        print(NO_API_KEY_MESSAGE)
    elif code == "interrupted":
        print(result.get("message") or "Прогон прерван")
    else:
        print(result.get("message") or ("Ошибка: %s" % code))


def _print_success(result, model):
    tokens = result.get("tokens") or {}
    print("Выбрано фото: %d из %d" % (len(result.get("selected") or []), result.get("total", 0)))
    print("Папка результата: %s" % result.get("output_folder"))
    print(
        "Анализ: новых %d, из кеша %d, ошибок %d"
        % (result.get("analyzed", 0), result.get("cached", 0), result.get("failed", 0))
    )
    print(
        "Токены: вход %d, выход %d"
        % (tokens.get("prompt", 0), tokens.get("completion", 0))
    )
    cost = result.get("cost")
    if cost is None:
        print("Стоимость: не рассчитана для модели %s" % model)
    else:
        print("Оценка стоимости: $%.4f" % cost)
    time_range = result.get("time_range")
    if time_range:
        print("Время съёмки: %s–%s" % (time_range[0], time_range[1]))
    warnings = result.get("warnings") or []
    if warnings:
        print("Предупреждения:")
        for warning in warnings:
            print(" - %s" % warning)


def main(argv=None):
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    try:
        _validate_args(parser, args)
    except SystemExit as exc:
        code = exc.code
        return code if isinstance(code, int) else 2

    photos_folder = args.photos
    if not photos_folder:
        photos_folder = _pick_photos_folder()
        if not photos_folder:
            return 2

    progress_callback, progress_state = _make_progress()
    try:
        result = build_album(
            photos_folder,
            count=args.count,
            output_dir=args.output_dir,
            model=args.model,
            workers=args.workers,
            image_size=args.image_size,
            series_span=args.series_span,
            hash_dist=args.hash_dist,
            refresh=args.refresh,
            limit=args.limit,
            progress_callback=progress_callback,
        )
    finally:
        _close_progress(progress_state)

    if "error" in result:
        _print_error(result)
        return 1
    _print_success(result, args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
