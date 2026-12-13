"""Tiny PNG thumbnails for the audit log.

The stored value is base64 TEXT and the 4096 limit applies to that text (the same
thing migration 002's ``octet_length`` check measures).

Previews are at most 14x14, so a 28x28 MNIST output is stored downsampled (a
quarter of its pixels), not as a copy. A preview is often still recognisable: it
is not anonymisation, and uploaded inputs are never passed here.
"""
from __future__ import annotations

import base64
import binascii
import io

from PIL import Image

from api.provenance import PNG_SIGNATURE

MAX_THUMBNAIL_B64_BYTES = 4096
MAX_SIDE = 14
MAX_SOURCE_PIXELS = 4096 * 4096


class ThumbnailError(ValueError):
    pass


def check_thumbnail_b64(thumbnail_b64: str) -> bytes:
    """Enforce text size, format and dimensions; returns the decoded PNG bytes."""
    if not isinstance(thumbnail_b64, str) or len(thumbnail_b64.encode("utf-8")) > MAX_THUMBNAIL_B64_BYTES:
        raise ThumbnailError(f"thumbnail base64 must be text of at most {MAX_THUMBNAIL_B64_BYTES} bytes")
    try:
        raw = base64.b64decode(thumbnail_b64, validate=True)
    except (binascii.Error, ValueError):
        raise ThumbnailError("thumbnail is not valid base64") from None
    if not raw.startswith(PNG_SIGNATURE):
        raise ThumbnailError("thumbnail is not a PNG")
    try:
        with Image.open(io.BytesIO(raw), formats=["PNG"]) as image:
            width, height = image.size
    except Exception:
        raise ThumbnailError("thumbnail is not a readable PNG") from None
    if max(width, height) > MAX_SIDE:
        raise ThumbnailError(f"thumbnail must be at most {MAX_SIDE}x{MAX_SIDE} pixels")
    return raw


def make_thumbnail(png_bytes: bytes) -> str:
    """Base64 text of a PNG at most ``MAX_SIDE`` pixels per side, metadata stripped."""
    try:
        with Image.open(io.BytesIO(png_bytes), formats=["PNG"]) as source:
            if source.width * source.height > MAX_SOURCE_PIXELS:
                raise ThumbnailError("source image is too large")
            image = source.convert("L" if source.mode in ("1", "L") else "RGB")
    except ThumbnailError:
        raise
    except Exception:
        raise ThumbnailError("could not read the PNG") from None
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.BOX)  # only ever shrinks
    image.info = {}  # drop ICC/EXIF/DPI copied from the source
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    check_thumbnail_b64(encoded)
    return encoded
