"""HDF5 snapshots and streaming discrete trajectory input."""

from ._common import FormatError
from ._validation import validate
from .trajectory import TrajectoryBlock, iter_trajectory_blocks, save_trajectories
from .view import TransitionNetworkView

__all__ = [
    "FormatError",
    "TransitionNetworkView",
    "validate",
    "TrajectoryBlock",
    "iter_trajectory_blocks",
    "save_trajectories",
]
