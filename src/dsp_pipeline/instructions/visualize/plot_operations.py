"""
Plots as pipeline operations.
"""

import inspect
import textwrap
import threading
from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from dsp_pipeline.data import DataInterface
from dsp_pipeline.instructions.instruction import register_instruction
from dsp_pipeline.instructions.parameters import Parameters, parameters_of
from dsp_pipeline.instructions.planning import SignalInfo, require_columns
from dsp_pipeline.instructions.visualize import drawing
from dsp_pipeline.instructions.visualize.visualizer import IVisualizer

# Matplotlib is not thread-safe, and pipelines can process several files at once.
_LOCK = threading.Lock()


def _common(
    *,
    path: str | Path | None = None,
    show_results: bool = False,
    title: str | None = None,
) -> None:
    """Declare the parameters common to all plots."""


_COMMON = """
    path : str, optional
        Image file to write, such as "plots/{id}_signal.png". ``{id}`` is replaced by the name of
        the data. The extension sets the format: png, svg or pdf.
    show_results : bool, optional
        Open the plot in a window. Default is False. Either this or path is required.
    title : str | None, optional
        Title of the plot. Default is the name of the data.
"""


def _document(draw: Callable[..., None]) -> str:
    """
    Combine the description of a drawing function with the parameters common to all plots.

    Parameters
    ----------
    draw : Callable

    Returns
    -------
    str
    """
    own = inspect.cleandoc(draw.__doc__ or "")
    return f"{own}\n{textwrap.dedent(_COMMON).strip()}"


class PlotOperation(IVisualizer):
    """
    Base for plots. Subclasses only choose the drawing function.
    """

    reads_time_data: bool = False

    @staticmethod
    @abstractmethod
    def _draw(*args: Any, **kwargs: Any) -> None:
        """
        Draw the plot. Called as ``_draw(figure, data, cols, **params)``.

        Parameters
        ----------
        args : Any
        kwargs : Any
        """

    def check_signal(
        self,
        cols: list[str] | None,
        params: dict[str, Any],
        info: SignalInfo,
    ) -> SignalInfo:
        """
        Check that the operation can work on a signal, before anything is processed.

        Parameters
        ----------
        cols : list[str] | None
        params : dict[str, Any]
        info : SignalInfo

        Returns
        -------
        SignalInfo
        """
        if self.reads_time_data:
            require_columns(cols, info)
        return info

    def accepted_parameters(self) -> Parameters:
        """
        Read the parameters from the calculation.

        Returns
        -------
        Parameters
        """
        return parameters_of(self._draw, skip=3) | parameters_of(_common)

    @staticmethod
    def check_combination(params: dict[str, Any]) -> None:
        """
        Check that the plot is saved or shown.

        Parameters
        ----------
        params : dict[str, Any]

        Raises
        ------
        ValueError
            If the plot would neither be saved nor shown.
        """
        if params["path"] is None and not params["show_results"]:
            raise ValueError("Set 'path' to save the plot or 'show_results' to open it.")

    def _visualize(
        self,
        data: DataInterface,
        cols: list[str] | None,
        params: dict[str, Any] | None,
    ) -> None:
        """
        Draw the plot and save it.

        Parameters
        ----------
        data : DataInterface
        cols : list[str] | None
        params : dict[str, Any] | None

        Raises
        ------
        ValueError
            If the plot would neither be saved nor shown.
        """
        options = dict(params or {})
        path = options.pop("path", None)
        show = options.pop("show_results", False)
        title = options.pop("title", data.id)
        self.check_combination({"path": path, "show_results": show})
        with _LOCK:
            # Only figures made by pyplot can be shown, but pyplot also keeps them in memory.
            figure = plt.figure() if show else Figure()
            self._draw(figure, data, cols, **options)
            finish(figure, title, None if path is None else str(path).replace("{id}", data.id))


def finish(figure: Figure, title: str | None, path: str | Path | None) -> None:
    """
    Add the title to a figure and save it.

    Parameters
    ----------
    figure : Figure
    title : str | None
    path : str | Path | None
        Folders are created as needed. None to not save the figure.
    """
    if title:
        style: dict[str, Any] = {"x": 0.01, "ha": "left", "fontsize": 12, "parse_math": False}
        figure.suptitle(title, color=drawing.INK, fontweight="bold", **style)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)


@register_instruction
class SignalPlot(PlotOperation):
    __doc__ = _document(drawing.draw_signal)
    instruction_name = "plot_signal"
    reads_time_data = True
    _draw = staticmethod(drawing.draw_signal)


@register_instruction
class SpectrumPlot(PlotOperation):
    __doc__ = _document(drawing.draw_spectrum)
    instruction_name = "plot_spectrum"
    _draw = staticmethod(drawing.draw_spectrum)


@register_instruction
class PsdPlot(PlotOperation):
    __doc__ = _document(drawing.draw_psd)
    instruction_name = "plot_psd"
    _draw = staticmethod(drawing.draw_psd)


@register_instruction
class SpectrogramPlot(PlotOperation):
    __doc__ = _document(drawing.draw_spectrogram)
    instruction_name = "plot_spectrogram"
    _draw = staticmethod(drawing.draw_spectrogram)


@register_instruction
class ScalogramPlot(PlotOperation):
    __doc__ = _document(drawing.draw_scalogram)
    instruction_name = "plot_scalogram"
    _draw = staticmethod(drawing.draw_scalogram)


@register_instruction
class BodePlot(PlotOperation):
    __doc__ = _document(drawing.draw_bode)
    instruction_name = "plot_bode"
    _draw = staticmethod(drawing.draw_bode)


@register_instruction
class HistogramPlot(PlotOperation):
    __doc__ = _document(drawing.draw_histogram)
    instruction_name = "plot_histogram"
    reads_time_data = True
    _draw = staticmethod(drawing.draw_histogram)
