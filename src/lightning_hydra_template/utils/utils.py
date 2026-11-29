from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any
from pathlib import Path
import warnings
import functools

import rootutils

from lightning_hydra_template.utils import pylogger, rich_utils

if TYPE_CHECKING:
    from collections.abc import Callable

    from omegaconf import DictConfig

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def setup_project_root(search_from: str | Path) -> Path:
    """Resolve the project root directory and set `PROJECT_ROOT`.

    Args:
        search_from: Starting file or directory path to search upward from.

    Returns:
        The resolved project root directory.
    """
    candidates: list[str | Path] = [search_from]
    env_root = os.environ.get("PROJECT_ROOT")
    if env_root:
        candidates.append(env_root)
    cwd = Path.cwd()
    candidates.append(cwd)

    for candidate in candidates:
        try:
            return rootutils.setup_root(candidate, indicator=".project-root", pythonpath=False)
        except FileNotFoundError:
            continue

    os.environ.setdefault("PROJECT_ROOT", str(cwd))
    return cwd


def extras(cfg: DictConfig) -> None:
    """Apply optional utilities before the task starts.

    Args:
        cfg: A DictConfig object containing the config tree.
    """
    if not cfg.get("extras"):
        log.warning("Extras config not found! <cfg.extras=null>")
        return

    if cfg.extras.get("ignore_warnings"):
        log.info("Disabling python warnings! <cfg.extras.ignore_warnings=True>")
        warnings.filterwarnings("ignore")

    if cfg.extras.get("enforce_tags"):
        log.info("Enforcing tags! <cfg.extras.enforce_tags=True>")
        rich_utils.enforce_tags(cfg, save_to_file=True)

    if cfg.extras.get("print_config"):
        log.info("Printing config tree with Rich! <cfg.extras.print_config=True>")
        rich_utils.print_config_tree(cfg, resolve=True, save_to_file=True)


def task_wrapper(
    task_func: Callable[[DictConfig], tuple[dict[str, Any], dict[str, Any]]],
) -> Callable[[DictConfig], tuple[dict[str, Any], dict[str, Any]]]:
    """Wrap a task function to log exceptions and clean up loggers on exit.

    Args:
        task_func: The task function to wrap.

    Returns:
        The wrapped task function.
    """

    @functools.wraps(task_func)
    def wrap(cfg: DictConfig) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            metric_dict, object_dict = task_func(cfg)
        except Exception:
            log.exception("")
            raise
        finally:
            log.info(f"Output dir: {cfg.paths.output_dir}")

            wandb = sys.modules.get("wandb")
            if wandb is not None and getattr(wandb, "run", None) is not None:
                log.info("Closing wandb!")
                wandb.finish()

        return metric_dict, object_dict

    return wrap


def get_metric_value(metric_dict: dict[str, Any], metric_name: str | None) -> float | None:
    """Retrieve a scalar metric value from `metric_dict`.

    Args:
        metric_dict: Mapping of logged metric names to values.
        metric_name: Name of the metric to retrieve.

    Returns:
        The float metric value, or None if `metric_name` is not provided.

    Raises:
        KeyError: If `metric_name` is not found in `metric_dict`.
    """
    if not metric_name:
        log.info("Metric name is None! Skipping metric value retrieval...")
        return None

    if metric_name not in metric_dict:
        msg = (
            f"Metric value not found! <metric_name={metric_name}>\n"
            "Make sure metric name logged in LightningModule is correct!\n"
            "Make sure `optimized_metric` name in `hparams_search` config is correct!"
        )
        raise KeyError(msg)

    raw_value = metric_dict[metric_name]
    metric_value = float(raw_value.item()) if hasattr(raw_value, "item") else float(raw_value)
    log.info(f"Retrieved metric value! <{metric_name}={metric_value}>")

    return metric_value
