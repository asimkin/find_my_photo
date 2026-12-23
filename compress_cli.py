#!/usr/bin/env python3
"""Сжатие JPEG-фото в папке до целевого размера из командной строки."""

import argparse
import os
import sys

from compress_core import (
    BYTES_PER_MB,
    CompressError,
    DEFAULT_MAX_QUALITY,
    DEFAULT_MAX_SIZE_MB,
    DEFAULT_MIN_QUALITY,
    compress_folder,
)


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Уменьшает размер JPEG-фото до заданного лимита на файл, "
        "сохраняя разрешение, EXIF и ICC (папка обрабатывается рекурсивно, на месте)."
    )
    parser.add_argument(
        "photos",
        nargs="?",
        default=None,
        help="Папка с фотографиями (если не задана и запуск интерактивный — спросит)",
    )
    parser.add_argument(
        "--max-size-mb", "-m", type=float, default=DEFAULT_MAX_SIZE_MB,
        help="Максимальный размер одного файла, МБ (по умолчанию %s)" % DEFAULT_MAX_SIZE_MB,
    )
    parser.add_argument(
        "--min-quality", type=int, default=DEFAULT_MIN_QUALITY,
        help="Нижняя граница качества JPEG (по умолчанию %s)" % DEFAULT_MIN_QUALITY,
    )
    parser.add_argument(
        "--max-quality", type=int, default=DEFAULT_MAX_QUALITY,
        help="Верхняя граница качества JPEG (по умолчанию %s)" % DEFAULT_MAX_QUALITY,
    )
    return parser


def _validate_args(parser, args):
    if args.max_size_mb <= 0:
        parser.error("--max-size-mb должен быть > 0")
    if not (1 <= args.min_quality <= args.max_quality <= 100):
        parser.error("качество должно быть в диапазоне 1..100 и min <= max")


def _pick_photos_folder():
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


def _print_success(result):
    print("Сжато: %d" % result["compressed"])
    print("Пропущено: %d" % result["skipped"])
    print("Ошибок: %d" % result["failed"])
    print(
        "Размер: %.1f МБ -> %.1f МБ"
        % (result["total_before"] / BYTES_PER_MB, result["total_after"] / BYTES_PER_MB)
    )
    for err in result["errors"]:
        print(" - %s: %s" % (err["path"], err["error"]))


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

    try:
        result = compress_folder(
            photos_folder,
            max_size_mb=args.max_size_mb,
            min_quality=args.min_quality,
            max_quality=args.max_quality,
        )
    except CompressError as exc:
        print(str(exc))
        return 1

    _print_success(result)
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
