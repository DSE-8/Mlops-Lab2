"""
Preprocessing library: the business logic shared by the CLI and the API.
"""

from PIL import Image


def resize(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    "Returns the image resized to the target size"
    return image.resize(target_size)
