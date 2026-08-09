"""
Logging utilities for experiments.

This module provides convenient logging helpers specifically designed
for the experiments in the Gyraph framework.

Note: This module provides simpler, experiment-focused utilities that wrap
the core logging functions from gyraph.utils.logging_config. Use these
when you want experiment-specific defaults without needing to manage
log formats and other details. For more control, use the core module directly.
"""

import logging
from pathlib import Path
from typing import Optional, Union, List, Dict, Any

from gyraph.utils.logging_config import (
    setup_logger,
    set_library_log_levels,
    EXPERIMENT_FORMAT,
)


def setup_experiment_logger(
    experiment_name: str,
    verbose: bool = True,
    log_to_file: bool = False,
    results_dir: Optional[Union[str, Path]] = None,
) -> logging.Logger:
    """
    Set up a logger for an experiment with sensible defaults.

    This is a convenience function that wraps the core logging setup
    with experiment-specific defaults.

    Parameters
    ----------
    experiment_name : str
        Name of the experiment. This will be used as the logger name
        and (optionally) as part of the log filename.
    verbose : bool, optional
        If True, log level is INFO. If False, log level is WARNING.
        This matches the existing verbose parameter pattern in experiments.
        Default is True.
    log_to_file : bool, optional
        If True, also log to a file. Default is False.
    results_dir : str or Path, optional
        Directory where log files should be saved. Only used if
        log_to_file is True. If None, logs to current directory.

    Returns
    -------
    logging.Logger
        Configured logger for the experiment.

    Examples
    --------
    >>> from experiments.logging_utils import setup_experiment_logger
    >>> logger = setup_experiment_logger("my_experiment", verbose=True)
    >>> logger.info("Starting experiment")

    >>> logger = setup_experiment_logger(
    ...     "my_experiment",
    ...     verbose=True,
    ...     log_to_file=True,
    ...     results_dir="results"
    ... )
    >>> logger.info("This will appear in console and file")
    """
    # Determine log level
    level = logging.INFO if verbose else logging.WARNING

    # Determine log file path
    log_file = None
    if log_to_file:
        if results_dir is not None:
            log_path = Path(results_dir)
        else:
            log_path = Path(".")
        log_file = log_path / f"{experiment_name}.log"

    # Create logger
    logger = setup_logger(
        name=experiment_name,
        level=level,
        log_file=log_file,
        format_string=EXPERIMENT_FORMAT,
        console=True,
    )

    # Suppress noisy libraries unless in DEBUG mode
    if level > logging.DEBUG:
        set_library_log_levels(logging.ERROR)

    return logger


class ExperimentLogger:
    """
    Context manager for experiment logging.

    This class provides a convenient way to set up logging for an
    experiment and automatically handle setup and teardown.

    Parameters
    ----------
    experiment_name : str
        Name of the experiment.
    verbose : bool, optional
        If True, log level is INFO. If False, log level is WARNING.
        Default is True.
    log_to_file : bool, optional
        If True, also log to a file. Default is False.
    results_dir : str or Path, optional
        Directory where log files should be saved.

    Examples
    --------
    >>> from experiments.logging_utils import ExperimentLogger
    >>> with ExperimentLogger("my_experiment", verbose=True) as logger:
    ...     logger.info("Starting experiment")
    ...     # Your experiment code here
    ...     logger.info("Experiment completed")
    """

    def __init__(
        self,
        experiment_name: str,
        verbose: bool = True,
        log_to_file: bool = False,
        results_dir: Optional[Union[str, Path]] = None,
    ):
        self.experiment_name = experiment_name
        self.verbose = verbose
        self.log_to_file = log_to_file
        self.results_dir = results_dir
        self.logger = None

    def __enter__(self) -> logging.Logger:
        """Set up the logger when entering the context."""
        self.logger = setup_experiment_logger(
            experiment_name=self.experiment_name,
            verbose=self.verbose,
            log_to_file=self.log_to_file,
            results_dir=self.results_dir,
        )
        return self.logger

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Clean up when exiting the context."""
        if self.logger is not None:
            # Log exception if one occurred
            if exc_type is not None:
                self.logger.error(
                    f"Experiment failed with {exc_type.__name__}: {exc_val}",
                    exc_info=True,
                )
            # Close handlers
            for handler in self.logger.handlers[:]:
                handler.close()
                self.logger.removeHandler(handler)
        return False  # Don't suppress exceptions


def print_section(logger: logging.Logger, title: str, width: int = 60) -> None:
    """
    Print a formatted section header to logs.

    This maintains the visual style of the existing print statements
    while using the logging system.

    Parameters
    ----------
    logger : logging.Logger
        Logger to use.
    title : str
        Title of the section.
    width : int, optional
        Width of the separator line. Default is 60.

    Examples
    --------
    >>> logger = setup_experiment_logger("my_experiment")
    >>> print_section(logger, "Data Loading")
    """
    logger.info("=" * width)
    logger.info(title)
    logger.info("=" * width)


def save_figures(
    figures: List[Any],
    filenames: List[str],
    results_dir: Union[str, Path],
    dpi: int = 300,
    bbox_inches: str = "tight",
    logger: Optional[logging.Logger] = None,
    **kwargs,
) -> List[str]:
    """
    Save multiple matplotlib figures to files.

    This utility function consolidates the common pattern of saving multiple
    figures with consistent parameters across experiments.

    Parameters
    ----------
    figures : List[Any]
        List of matplotlib figure objects to save.
    filenames : List[str]
        List of filenames (without path) for each figure.
        Must have the same length as figures.
    results_dir : str or Path
        Directory where figures should be saved.
        Will be created if it doesn't exist.
    dpi : int, optional
        DPI resolution for saved figures. Default is 300.
    bbox_inches : str, optional
        Bounding box setting for saved figures. Default is "tight".
    logger : logging.Logger, optional
        Logger to use for logging save operations. If None, no logging is done.
    **kwargs
        Additional keyword arguments to pass to fig.savefig().

    Returns
    -------
    List[str]
        List of full paths to the saved figure files.

    Raises
    ------
    ValueError
        If the number of figures and filenames don't match.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> fig1, ax1 = plt.subplots()
    >>> fig2, ax2 = plt.subplots()
    >>> paths = save_figures(
    ...     figures=[fig1, fig2],
    ...     filenames=["plot1.png", "plot2.png"],
    ...     results_dir="results"
    ... )

    >>> logger = setup_experiment_logger("my_experiment")
    >>> paths = save_figures(
    ...     figures=[fig1, fig2],
    ...     filenames=["plot1.png", "plot2.png"],
    ...     results_dir="results",
    ...     logger=logger
    ... )
    """
    if len(figures) != len(filenames):
        raise ValueError(
            f"Number of figures ({len(figures)}) must match "
            f"number of filenames ({len(filenames)})"
        )

    # Ensure results directory exists
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    saved_paths = []
    for fig, filename in zip(figures, filenames):
        if fig is None:
            continue  # Skip if figure is None
        filepath = results_path / filename
        fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches, **kwargs)
        saved_paths.append(str(filepath))

        if logger is not None:
            logger.debug(f"Saved figure to: {filepath}")

    return saved_paths


def save_figures_dict(
    figures_dict: Dict[str, Any],
    results_dir: Union[str, Path],
    dpi: int = 300,
    bbox_inches: str = "tight",
    logger: Optional[logging.Logger] = None,
    **kwargs,
) -> Dict[str, str]:
    """
    Save multiple matplotlib figures to files using a dictionary.

    This is a convenience wrapper around save_figures() that accepts
    a dictionary mapping filenames to figures.

    Parameters
    ----------
    figures_dict : Dict[str, Any]
        Dictionary mapping filenames (without path) to matplotlib figure objects.
    results_dir : str or Path
        Directory where figures should be saved.
        Will be created if it doesn't exist.
    dpi : int, optional
        DPI resolution for saved figures. Default is 300.
    bbox_inches : str, optional
        Bounding box setting for saved figures. Default is "tight".
    logger : logging.Logger, optional
        Logger to use for logging save operations. If None, no logging is done.
    **kwargs
        Additional keyword arguments to pass to fig.savefig().

    Returns
    -------
    Dict[str, str]
        Dictionary mapping filenames to full paths of saved files.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> fig1, ax1 = plt.subplots()
    >>> fig2, ax2 = plt.subplots()
    >>> paths = save_figures_dict(
    ...     figures_dict={
    ...         "plot1.png": fig1,
    ...         "plot2.png": fig2
    ...     },
    ...     results_dir="results"
    ... )
    """
    filenames = list(figures_dict.keys())
    figures = list(figures_dict.values())

    saved_paths = save_figures(
        figures=figures,
        filenames=filenames,
        results_dir=results_dir,
        dpi=dpi,
        bbox_inches=bbox_inches,
        logger=logger,
        **kwargs,
    )

    return dict(zip(filenames, saved_paths))
