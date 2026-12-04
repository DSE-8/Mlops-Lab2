"""
Integration testing with the CLI

"""

from cli.cli import cli
from click.testing import CliRunner


def test_help():
    """Tests the command-line interface help message."""
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "Show this message and exit." in result.output


def test_predict():
    """Tests the command-line interface help message."""
    runner = CliRunner()
    result = runner.invoke(cli, ["predict", "img.png", "32", "32"])
    assert result.exit_code == 0
    assert "Cat" in result.output or "Dog" in result.output
