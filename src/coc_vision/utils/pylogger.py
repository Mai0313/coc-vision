from __future__ import annotations

from typing import TYPE_CHECKING, Any
import logging

from lightning_utilities.core.rank_zero import rank_prefixed_message
from lightning.pytorch.utilities.rank_zero import rank_zero_only

if TYPE_CHECKING:
    from collections.abc import Mapping


class RankedLogger(logging.LoggerAdapter[logging.Logger]):
    """A multi-GPU-friendly command line logger."""

    def __init__(
        self,
        name: str = __name__,
        rank_zero_only: bool = False,
        extra: Mapping[str, object] | None = None,
    ) -> None:
        """Initialize a rank-aware logger.

        Args:
            name: The name of the logger.
            rank_zero_only: Whether to restrict all logs to the rank zero process.
            extra: Optional contextual mapping passed to `logging.LoggerAdapter`.
        """
        logger = logging.getLogger(name)
        super().__init__(logger=logger, extra=extra)
        self.rank_zero_only = rank_zero_only

    def log(
        self,
        level: int,
        msg: object,
        *args: object,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Delegate a log call after prefixing the message with the current rank.

        Args:
            level: Logging level.
            msg: Message to log.
            *args: Additional positional arguments for the underlying logger.
            **kwargs: Additional keyword arguments for the underlying logger. Supports an
                optional `rank: int | None` keyword to restrict logging to a specific rank
                when `rank_zero_only` is False.

        Raises:
            TypeError: If `rank` is provided and is not an `int` or `None`.
            RuntimeError: If `rank_zero_only.rank` has not been set.
        """
        rank = kwargs.pop("rank", None)
        if rank is not None and not isinstance(rank, int):
            err_msg = f"`rank` must be an int or None, got {type(rank).__name__}."
            raise TypeError(err_msg)

        if self.isEnabledFor(level):
            processed_msg, processed_kwargs = self.process(msg, kwargs)
            current_rank = getattr(rank_zero_only, "rank", None)
            if current_rank is None:
                err_msg = "The `rank_zero_only.rank` needs to be set before use"
                raise RuntimeError(err_msg)
            prefixed_msg = rank_prefixed_message(str(processed_msg), current_rank)
            if self.rank_zero_only:
                if current_rank == 0:
                    self.logger.log(level, prefixed_msg, *args, **processed_kwargs)
            elif rank is None or current_rank == rank:
                self.logger.log(level, prefixed_msg, *args, **processed_kwargs)
