"""The legend of a figure, given or described from its content."""

from sbmlsim.data import Data
from sbmlsim.plot import Axis, Band, Figure


def _figure(caption: str | None = None) -> Figure:
    """A figure of two panels of the simulations of A and the data of A."""
    figure = Figure(experiment=None, sid="fig", num_cols=2, caption=caption)
    plots = figure.create_plots(
        xaxis=Axis("time", unit="h"), yaxis=Axis("plasma A", unit="nM")
    )
    plots[0].set_title("day 1")
    plots[1].set_title("day 15")
    for plot in plots:
        plot.curve(x=Data("time", task="task"), y=Data("[A]", task="task"), label="A")
    plots[0].curve(
        x=Data("time", dataset="d"),
        y=Data("A", dataset="d"),
        yerr=Data("A_sd", dataset="d"),
        label="data",
        marker="o",
        linestyle="",
    )
    return figure


def test_the_legend_describes_the_figure() -> None:
    assert _figure().caption_text() == (
        "Plasma A [nM] over time [h] in 2 panels (day 1; day 15). Lines are the"
        " simulations of the model and markers the measured data with their"
        " error bars."
    )


def test_a_given_legend_wins() -> None:
    figure = _figure(caption="The plasma concentrations of A after 10 mg.")
    assert figure.caption_text() == "The plasma concentrations of A after 10 mg."


def test_the_legend_is_serialized() -> None:
    figure = _figure()
    assert figure.to_dict()["caption"] == figure.caption_text()


def test_the_legend_of_a_figure_of_simulations_and_bands() -> None:
    figure = Figure(experiment=None, sid="fig")
    plot = figure.create_plots(xaxis=Axis("time"), yaxis=Axis("A", unit="mM"))[0]
    plot.add_band(
        Band(
            x=Data("time", task="task"),
            y=Data("[A]", task="task"),
            across="draw",
            quantiles=(0.05, 0.95),
        )
    )
    plot.curve(
        x=Data("time", task="scan"), y=Data("[A]", task="scan"), label="A", over="dose"
    )
    assert figure.caption_text() == (
        "A [mM] over time. Lines are the simulations of the model, one per point"
        " of the scan; bands the 5% to 95% quantiles of the simulations across"
        " the draw."
    )


def test_the_legend_counts_many_quantities() -> None:
    figure = Figure(experiment=None, sid="fig", num_rows=2, num_cols=4)
    plots = figure.create_plots(xaxis=Axis("time", unit="h"))
    for k, plot in enumerate(plots):
        plot.set_yaxis(f"q{k}", unit="mM")
        plot.curve(x=Data("time", task="t"), y=Data(f"[q{k}]", task="t"), label="q")
    assert figure.caption_text() == (
        "Q0 [mM], q1 [mM], q2 [mM], q3 [mM], q4 [mM] and 3 other quantities over"
        " time [h] in 8 panels. Lines are the simulations of the model."
    )


def test_data_with_markers_and_lines_are_markers() -> None:
    """Measured data drawn as markers joined by lines are its markers."""
    figure = Figure(experiment=None, sid="fig")
    plot = figure.create_plots(xaxis=Axis("time"), yaxis=Axis("A"))[0]
    plot.curve(
        x=Data("time", dataset="d"),
        y=Data("A", dataset="d"),
        label="data",
        marker="s",
        linestyle="--",
    )
    assert figure.caption_text() == "A over time. Markers are the measured data."


def test_the_legend_names_the_simulations_of_a_figure_without_data() -> None:
    """The doses of a dose dependency are told apart by their labels alone."""
    figure = Figure(experiment=None, sid="fig", num_cols=2)
    plots = figure.create_plots(xaxis=Axis("time", unit="h"))
    for k, plot in enumerate(plots):
        plot.set_yaxis(f"q{k}", unit="mM")
        for dose in (4, 8, 12):
            plot.curve(
                x=Data("time", task=f"t{dose}"),
                y=Data(f"[q{k}]", task=f"t{dose}"),
                label=f"{dose} mg",
            )
    assert figure.caption_text() == (
        "Q0 [mM] and q1 [mM] over time [h] in 2 panels. Lines are the simulations"
        " of the model (4 mg, 8 mg and 12 mg)."
    )


def test_the_legend_names_no_labels_of_simulations_with_data() -> None:
    """With measured data the legend of the figure names the labels."""
    figure = _figure()
    figure.subplots[1].plot.curve(
        x=Data("time", task="other"), y=Data("[A]", task="other"), label="B"
    )
    assert "simulations of the model and markers" in figure.caption_text()
