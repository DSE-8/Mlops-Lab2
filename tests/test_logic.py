"""
Unit testing of the application's logic
"""

from PIL import Image, ImageChops
import pytest
import random

from mylib.preprocessing import resize
from mylib.classifier import predict


@pytest.fixture
def black_64x64():
    return Image.new(mode="RGB", size=(64, 64))


def test_resize(black_64x64):
    target_size = (32, 32)
    expected = Image.new(mode="RGB", size=target_size)
    img = resize(black_64x64, target_size)
    diff = ImageChops.difference(img, expected)
    assert diff.getbbox() is None


def test_predict(black_64x64):
    random.seed(42)
    assert predict(black_64x64) == "Cat"
