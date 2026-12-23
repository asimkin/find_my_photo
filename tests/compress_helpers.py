import os

from PIL import Image


def make_noise_jpeg(path, shape=(800, 600), quality=95, exif=None):
    """Синтетический шумный JPEG: плохо жмётся, поэтому всегда большой."""
    width, height = shape
    raw = os.urandom(width * height * 3)
    img = Image.frombytes("RGB", shape, raw)
    kwargs = {"format": "JPEG", "quality": quality}
    if exif is not None:
        kwargs["exif"] = exif
    img.save(path, **kwargs)
