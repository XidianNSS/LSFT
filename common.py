import logging
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch


GENERATION_DATASETS = {"samsum", "dolly"}


def is_generation_task(dataset_name):
    return dataset_name in GENERATION_DATASETS


def configure_compact_library_output():
    if os.environ.get("LSFT_COMPACT_LOG") != "1":
        return

    import datasets
    from datasets.utils import logging as datasets_logging
    from transformers.utils import logging as transformers_logging

    disable_progress = getattr(datasets, "disable_progress_bars", None)
    if disable_progress is None:
        disable_progress = getattr(datasets, "disable_progress_bar", None)
    if disable_progress is not None:
        disable_progress()
    datasets_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    transformers_logging.set_verbosity_error()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_num_labels(dataset_name):
    if is_generation_task(dataset_name):
        raise ValueError(f"{dataset_name} is a generation task and has no class labels")
    if dataset_name == "mnli":
        return 3
    if dataset_name == "stsb":
        return 1
    return 2


def setup_logger(args):
    explicit_log_path = os.environ.get("LSFT_LOG_FILE")
    if explicit_log_path:
        log_path = os.path.abspath(explicit_log_path)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
    else:
        log_dir = os.path.join(
            args.log_root,
            "lsft",
            args.model_name.replace("/", "_"),
            args.dataset,
        )
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        tag = f"_{args.run_tag}" if args.run_tag else ""
        filename = f"{args.mode}_seed{args.seed}{tag}_{timestamp}_{os.getpid()}.log"
        log_path = os.path.join(log_dir, filename)

    logger = logging.getLogger("lsft")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if os.environ.get("LSFT_QUIET_CONSOLE") != "1":
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    logger.info("LSFT started | args=%s", json.dumps(vars(args), ensure_ascii=False))
    logger.info("Log file: %s", log_path)
    return logger
