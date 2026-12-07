"""Shared helper utilities for text cleaning, normalization, timing, and logging."""

from __future__ import annotations

import logging
import re
import time
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np


def get_logger(name: str = "recsys") -> logging.Logger:
    """Return a configured application logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def clean_text(value: Any) -> str:
    """Normalize arbitrary text fields by stripping whitespace and collapsing spaces."""
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def parse_tokens(value: Any, sep: str = "|") -> list[str]:
    """Split a delimited string of genres or tags into unique cleaned tokens."""
    text = clean_text(value)
    if not text or text.lower() in {"(no genres listed)", "none", "nan", "unknown"}:
        return []
    parts = [p.strip() for p in re.split(r"[|,;]", text) if p.strip()]
    seen: set[str] = set()
    result: list[str] = []
    for part in parts:
        key = part.lower()
        if key not in seen:
            seen.add(key)
            result.append(part)
    return result


def min_max_normalize(values: np.ndarray, default: float = 0.0) -> np.ndarray:
    """Scale a 1D numpy array to [0.0, 1.0] safely even when min == max."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    vmin = np.nanmin(arr)
    vmax = np.nanmax(arr)
    if np.isnan(vmin) or np.isnan(vmax) or np.isclose(vmax, vmin):
        return np.full_like(arr, fill_value=default, dtype=np.float64)
    normed = (arr - vmin) / (vmax - vmin)
    return np.nan_to_num(normed, nan=default)


@contextmanager
def log_duration(task_name: str, logger: logging.Logger | None = None) -> Iterator[None]:
    """Measure and log elapsed wall time for a code block."""
    log = logger or get_logger()
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    log.info("%s completed in %.3fs", task_name, elapsed)
