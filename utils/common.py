"""Helpers for constructing model message content."""

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image


def image_message(image: str | Path | Image.Image) -> dict[str, Any]:
    """Build an image content block, preserving file bytes or the Pillow format.

    Pillow images without a format use PNG. Preserves dimensions and leaves
    caller-owned images open and unmodified.
    Relative paths are resolved against the current working directory.
    """
    if isinstance(image, (str, Path)):
        data = Path(image).read_bytes()
        with BytesIO(data) as buffer, Image.open(buffer) as opened:
            image_format = opened.format
            opened.verify()
    elif isinstance(image, Image.Image):
        image_format = image.format or "PNG"
        with BytesIO() as buffer:
            if image_format == "PNG" and image.mode == "CMYK":
                with image.convert("RGB") as rgb_image:
                    rgb_image.save(buffer, format=image_format)
            else:
                image.save(buffer, format=image_format)
            data = buffer.getvalue()
    else:
        raise TypeError("image must be a local path or a Pillow Image")

    Image.init()
    mime = Image.MIME[image_format]
    encoded = base64.b64encode(data).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{encoded}"},
    }
