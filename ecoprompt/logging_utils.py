"""Experiment logging: a log file per run plus machine-readable JSON results."""
import json
import logging
import platform
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch

from .config import LOGS, RESULTS, SEED


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_logger(name: str) -> logging.Logger:
    """Logger that writes to stdout and logs/<name>.log (overwritten each run)."""
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOGS / f"{name}.log", mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.info("run started %s", datetime.now().isoformat(timespec="seconds"))
    log.info("env: %s", json.dumps(environment()))
    return log


def environment() -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads(),
    }
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
    return env


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


def save_json(obj, name: str):
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")
    return path


class Timer:
    """with Timer() as t: ...; t.s -> seconds (perf_counter)."""

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0
