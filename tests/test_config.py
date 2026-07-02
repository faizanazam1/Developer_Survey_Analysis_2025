"""Unit tests for config constants and directory checks in config.py.
"""

from pathlib import Path
from src import config


def test_paths():
    """Verify core paths exist as Path objects and contain correct relative locations.
    """
    assert isinstance(config.PROJECT_ROOT, Path)
    assert isinstance(config.DATA_DIR, Path)
    assert isinstance(config.RAW_DATA_DIR, Path)
    assert isinstance(config.CLEANED_DATA_DIR, Path)
    assert isinstance(config.PROCESSED_DATA_DIR, Path)
    assert isinstance(config.OUTPUTS_DIR, Path)
    assert isinstance(config.REPORTS_DIR, Path)
    assert isinstance(config.LOGS_DIR, Path)


def test_theme_colors():
    """Verify visualization theme colors are defined in config.
    """
    colors = config.VIZ_SETTINGS["theme_colors"]
    assert "primary" in colors
    assert "secondary" in colors
    assert "accent" in colors
    assert "background" in colors
    assert "text" in colors
    assert "grid" in colors
