"""
Main CLI or app entry point
"""

from PIL import Image
import click
from mylib.preprocessing import resize
from mylib.classifier import predict


@click.group()
def cli():
    """Main CLI to perform image classification."""


@cli.command("predict")
@click.argument("file", type=str)
@click.argument("size", nargs=2, type=int)
def add_cli(file, size):
    """Resize a provided image to the target size and predicts the class

    Example:
        uv run python -m cli.cli predict img.png 32 32
    """
    with Image.open(file) as raw_img:
        img = resize(raw_img, size)
    cls = predict(img)
    click.echo(click.style(cls, fg="green"))


# Main entry point
if __name__ == "__main__":
    # pylint: disable=no-value-for-parameter
    cli()
