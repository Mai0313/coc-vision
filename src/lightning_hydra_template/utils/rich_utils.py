from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path

import rich
from omegaconf import OmegaConf, DictConfig, open_dict
import rich.tree
from hydra.types import RunMode
from rich.prompt import Prompt
import rich.syntax
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from lightning_hydra_template.utils import pylogger

if TYPE_CHECKING:
    from collections.abc import Sequence

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


@rank_zero_only
def print_config_tree(
    cfg: DictConfig,
    print_order: Sequence[str] = (
        "data",
        "model",
        "callbacks",
        "logger",
        "trainer",
        "paths",
        "extras",
    ),
    resolve: bool = False,
    save_to_file: bool = False,
) -> None:
    """Print the contents of a DictConfig as a tree using Rich.

    Args:
        cfg: A DictConfig composed by Hydra.
        print_order: Order in which top-level config sections are printed.
        resolve: Whether to resolve interpolations in `cfg`.
        save_to_file: Whether to write the rendered tree to `config_tree.log`.
    """
    style = "dim"
    tree = rich.tree.Tree("CONFIG", style=style, guide_style=style)

    queue: list[str] = []

    for field in print_order:
        if field in cfg:
            queue.append(field)
        else:
            log.warning(
                f"Field '{field}' not found in config. Skipping '{field}' config printing..."
            )

    for field in cfg:
        field_name = str(field)
        if field_name not in queue:
            queue.append(field_name)

    for field in queue:
        branch = tree.add(field, style=style, guide_style=style)

        config_group = cfg[field]
        if isinstance(config_group, DictConfig):
            branch_content = OmegaConf.to_yaml(config_group, resolve=resolve)
        else:
            branch_content = str(config_group)

        branch.add(rich.syntax.Syntax(branch_content, "yaml"))

    rich.print(tree)

    if save_to_file:
        with Path(cfg.paths.output_dir, "config_tree.log").open("w", encoding="utf-8") as file:
            rich.print(tree, file=file)


@rank_zero_only
def enforce_tags(cfg: DictConfig, save_to_file: bool = False) -> None:
    """Prompt for tags when none are provided in config.

    Args:
        cfg: A DictConfig composed by Hydra.
        save_to_file: Whether to export tags to `tags.log`.

    Raises:
        ValueError: If launched as a multirun without tags.
    """
    if not cfg.get("tags"):
        hydra_cfg = HydraConfig.get()
        is_multirun = hydra_cfg.mode == RunMode.MULTIRUN or (
            isinstance(hydra_cfg, DictConfig) and OmegaConf.select(hydra_cfg, "job.id") is not None
        )
        if is_multirun:
            msg = "Specify tags before launching a multirun!"
            raise ValueError(msg)

        log.warning("No tags provided in config. Prompting user to input tags...")
        raw_tags = Prompt.ask("Enter a list of comma separated tags", default="dev")
        tags = [t.strip() for t in raw_tags.split(",") if t != ""]

        with open_dict(cfg):
            cfg.tags = tags

        log.info(f"Tags: {cfg.tags}")

    if save_to_file:
        with Path(cfg.paths.output_dir, "tags.log").open("w", encoding="utf-8") as file:
            rich.print(cfg.tags, file=file)
