"""The Slurm executor, on top of submitit."""

from up_lab.executors.slurm.controller import run_slurm

__all__ = ["run_slurm"]
