"""
Classifier library: the business logic shared by the CLI and the API.
"""

from PIL import Image
import random

Classes = ["Cat", "Dog"]


def predict(_image: Image.Image) -> str:
    """Predicts the class of the image."""
    n = random.randint(0, 1)
    return Classes[n]
