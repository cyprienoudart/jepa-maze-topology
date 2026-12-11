"""Topology of a small action-conditioned JEPA's latent space, tracked during training."""

import os
from pathlib import Path

__version__ = "0.1.0"


def data_dir() -> Path:
    """Root of the heavy data (trajectories, checkpoints, embeddings), kept outside the repository.

    Set by the JEPA_MAZE_TOPOLOGY_DATA environment variable.
    """
    value = os.environ.get("JEPA_MAZE_TOPOLOGY_DATA")
    if not value:
        raise RuntimeError(
            "JEPA_MAZE_TOPOLOGY_DATA is not set: point it to a directory outside the repo"
        )
    return Path(value).expanduser()
