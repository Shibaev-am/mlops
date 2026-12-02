from io import BytesIO

import pytest
from model import MAX_PIXELS, CaptionInput
from PIL import Image
from pydantic import ValidationError


def test_image_at_pixel_limit():
    image = Image.new("RGB", (1024, 1024))
    assert image.width * image.height == MAX_PIXELS
    out = BytesIO()
    image.save(out, format="PNG")
    data = out.getvalue()
    assert CaptionInput(image=data).image == data


def test_gif_is_rejected():
    out = BytesIO()
    Image.new("RGB", (16, 16)).save(out, format="GIF")
    with pytest.raises(ValidationError, match="Only JPEG and PNG are supported"):
        CaptionInput(image=out.getvalue())
