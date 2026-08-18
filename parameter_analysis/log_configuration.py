"""Shared logging configuration for command-line tools."""

from __future__ import annotations

import logging
from pathlib import Path

LOGGER_NAME = "parameter_analysis"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def configure_logging(
    level: str,
    log_file: Path,
    logger_name: str = LOGGER_NAME,
) -> logging.Logger:
    """Configure UTF-8 console and file logging and return the project logger."""

    normalized_level = level.upper()
    if normalized_level not in LOG_LEVELS:
        raise ValueError(f"Unsupported log level: {level}")

    log_file.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logging.basicConfig(
        level=getattr(logging, normalized_level),
        handlers=[console_handler, file_handler],
        force=True,
    )
    return logging.getLogger(logger_name)
