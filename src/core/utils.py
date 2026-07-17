import argparse
import logging
import os
import random
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd


def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and pandas for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    pd.set_option("mode.copy_on_write", True)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a simple root logger for scripts and notebooks."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger()


def find_project_root(start: Optional[Path | str] = None) -> Path:
    """Walk upward from a path and return the project root directory."""
    current = Path(start or Path.cwd()).resolve()
    if current.is_file():
        current = current.parent

    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").exists() or (candidate / "config.yaml").exists():
            return candidate

    return current


def parse_args(
    description: str,
    args: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    """Parse command-line arguments with a simple, reusable interface.

    Parameters
    ----------
    description : str
        Description shown in the CLI help message.
    args : Optional[Sequence[str]]
        Optional list of arguments to parse. If None, uses sys.argv[1:].

    Returns
    -------
    argparse.Namespace
        Parsed arguments object.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=str, default=None, help="Path to a config file")
    parser.add_argument("--input", type=str, default=None, help="Path to the input data")
    parser.add_argument("--output", type=str, default=None, help="Path to the output data")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser.parse_args(args)
