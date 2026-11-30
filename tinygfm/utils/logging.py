"""Structured logger writing to stdout and an optional file."""

import logging
import sys
from pathlib import Path
from typing import Optional


_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Return a logger that writes to stdout and optionally to *log_file*.

    Calling this function multiple times with the same *name* returns the same
    logger without adding duplicate handlers.

    Args:
        name: Logger name, usually ``__name__`` of the calling module.
        log_file: If given, also write to this file (created if it does not exist).
        level: Logging level (default INFO).

    Returns:
        Configured :class:`logging.Logger`.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # already configured

    logger.setLevel(level)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    logger.addHandler(stdout_handler)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def configure_root_logger(
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
) -> None:
    """Configure the root logger for the whole tinygfm package.

    Args:
        log_file: Optional path for the log file.
        level: Logging level.
    """
    get_logger("tinygfm", log_file=log_file, level=level)
