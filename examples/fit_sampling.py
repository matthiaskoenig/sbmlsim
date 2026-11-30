"""Example showing the sampling of parameter start values for a fit.

The sampling types of `sbmlsim.fit.options.SamplingType` are compared on the three
parameters of the PK fit of the HCTZ example, whose bounds span decades; `START`
does not sample and shows the one point every run starts from. The start values
are the ones sbmlsim-core draws for the runs of a fit of the seed
(`OptimizationProblem.start_values`). The figure is written to `fit_sampling.svg`
in the working directory.
"""

import pandas as pd

from examples.hctz_fitting.fitting.fitting import FIT_DEFINITIONS
from sbmlsim.console import console
from sbmlsim.fit import FitParameter
from sbmlsim.fit.options import SamplingType
from sbmlsim.plot import Chart, ChartAxis

PAD = 1.4  # factor between a bound and the edge of a panel, so no marker is cut


def plot_samples(
    samples: dict[str, pd.DataFrame], parameters: list[FitParameter], path: str
) -> None:
    """Plot the first two parameters of the samples for every sampling type.

    Every panel spans the bounds of the two parameters, so the panels compare.
    """
    p_x, p_y = parameters[0], parameters[1]

    ncols = 3
    nrows = -(-len(samples) // ncols)
    chart = Chart(width=360 * ncols, height=360 * nrows, rows=nrows, columns=ncols)
    for k, (key, df) in enumerate(samples.items()):
        plot = chart.plot(
            k // ncols,
            k % ncols,
            title=key,
            x=ChartAxis(
                label=p_x.pid,
                scale="log",
                min=p_x.lower_bound / PAD,
                max=p_x.upper_bound * PAD,
            ),
            y=ChartAxis(
                label=p_y.pid,
                scale="log",
                min=p_y.lower_bound / PAD,
                max=p_y.upper_bound * PAD,
            ),
            legend=False,
        )
        plot.curve(
            df[p_x.pid].to_numpy(),
            df[p_y.pid].to_numpy(),
            line="none",
            marker="square",
            size=8,
            opacity=0.9,
            color="#000000",
        )

    chart.save(path)


def run_sampling_example() -> None:
    """Create and plot samples for all sampling types."""
    definition = FIT_DEFINITIONS["PK"]
    problem = definition.problem(opid="fit_sampling")
    problem.initialize(definition.settings)
    parameters: list[FitParameter] = problem.parameters
    samples: dict[str, pd.DataFrame] = {}
    for sampling in SamplingType:
        console.rule(title=sampling.name, align="left", style="white")
        starts = problem.start_values(size=10, sampling=sampling, seed=1234)
        df = pd.DataFrame(starts, columns=pd.Index(problem.pids))
        console.print(df)
        samples[sampling.name] = df

    plot_samples(samples, parameters=parameters, path="fit_sampling.svg")


if __name__ == "__main__":
    run_sampling_example()
