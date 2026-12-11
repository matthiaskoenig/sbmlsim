"""The settings of the Slurm executor of the run layer (`sbmlsim.run.slurm`).

The settings are the user's, never the project's: the partition, the account
and the limits of a cluster. They are read from a TOML file, the one given,
else `$SBMLSIM_SLURM_CONFIG`, else `~/.config/sbmlsim/slurm.toml`, and are the
defaults without one, e.g.

    partition = "standard"
    mem_per_cpu = "2G"
    command_cpus = 16

    [merge_cpus]
    uncertainty = 4

    [time]
    unit = "12:00:00"
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sbmlsim.run.kinds import ConfigurationError

#: the variable of the path of the settings file
CONFIG_VARIABLE = "SBMLSIM_SLURM_CONFIG"
#: the settings file of the user without the variable, relative to the home
DEFAULT_CONFIG = Path(".config") / "sbmlsim" / "slurm.toml"
#: the time limits of the jobs by their role, `sbatch --time`
DEFAULT_TIME = {
    "unit": "1-00:00:00",
    "merge": "1-00:00:00",
    "whole": "1-00:00:00",
    "command": "1-00:00:00",
}
#: the kinds which run in the process of the caller, not as a job: they are
#: short and some of them write into a temporary directory of the caller
DEFAULT_LOCAL_KINDS = frozenset({"adopt", "factory", "report", "petab", "fisher"})


class SlurmSettings(BaseModel):
    """The settings of the jobs of the Slurm executor.

    Attributes:
        partition: the partition of the jobs of an analysis, the default
            partition of the cluster without.
        account: the account of the jobs, `sbatch --account`.
        qos: the quality of service of the jobs, `sbatch --qos`.
        unit_cpus: the CPUs of a unit; a unit runs serially, so 1.
        merge_cpus: the CPUs of the merge by kind, 1 for a kind not named. The
            merge of a fit which profiles its parameters gets one CPU per
            profiled parameter unless the kind `fit` is named here.
        whole_cpus: the CPUs of a kind which runs whole when the caller gives
            no number of workers.
        mem_per_cpu: the memory of a CPU of every job, `sbatch --mem-per-cpu`.
        time: the time limits of the jobs by their role (`unit`, `merge`,
            `whole`, `command`), `sbatch --time`; a role not named has the
            default of `DEFAULT_TIME`. A command submitted as a job
            (`submit_command`) whose size is not estimated has the limit of
            `command`.
        command_cpus: the CPUs of a command submitted as a job, the most a
            command which says what it needs asks for, e.g. a fit of fewer
            starts asks for fewer (`fit_job`).
        local_kinds: the kinds which run in the process of the caller.
        sbatch_args: further arguments of every `sbatch`.
        env: environment variables of every job.
        python: the python of the jobs, the python of the caller without; the
            jobs need the environment of the caller on a shared file system.
        poll_seconds: the seconds between two polls of `sacct`.
        unknown_seconds: the seconds `sacct` may not list the jobs of a run
            before `wait` gives up, as without accounting or on another
            cluster.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    unit_cpus: int = Field(1, ge=1)
    merge_cpus: dict[str, int] = Field(default_factory=dict)
    whole_cpus: int = Field(4, ge=1)
    mem_per_cpu: str = "4G"
    time: dict[str, str] = Field(default_factory=dict)
    command_cpus: int = Field(16, ge=1)
    local_kinds: frozenset[str] = DEFAULT_LOCAL_KINDS
    sbatch_args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    python: str | None = None
    poll_seconds: float = Field(30.0, gt=0)
    unknown_seconds: float = Field(600.0, gt=0)

    def time_of(self, role: str) -> str:
        """Get the time limit of the jobs of a role."""
        return self.time.get(role, DEFAULT_TIME[role])


def load_slurm_settings(path: Path | None = None) -> SlurmSettings:
    """Read the settings of the Slurm executor.

    Args:
        path: the TOML file, else `$SBMLSIM_SLURM_CONFIG`, else
            `~/.config/sbmlsim/slurm.toml`; the defaults without a file.

    Raises:
        ConfigurationError: for a file which is given but missing, which is no
            TOML or whose settings are invalid, e.g. an unknown field.
    """
    given = path or (
        Path(os.environ[CONFIG_VARIABLE]) if os.environ.get(CONFIG_VARIABLE) else None
    )
    candidate = given or Path.home() / DEFAULT_CONFIG
    if not candidate.exists():
        if given is not None:
            raise ConfigurationError(
                f"The settings of Slurm '{candidate}' do not exist."
            )
        return SlurmSettings()
    try:
        data = tomllib.loads(candidate.read_text(encoding="utf-8"))
        return SlurmSettings.model_validate(data)
    except (tomllib.TOMLDecodeError, ValidationError) as err:
        raise ConfigurationError(
            f"The settings of Slurm '{candidate}' are invalid: {err}"
        ) from err
