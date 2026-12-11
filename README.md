# jepa-maze-topology

Tracking the shape of a small JEPA world model's latent space while it trains.

> Work in progress. The repository currently holds the project setup only; the code arrives task by task.

## Question

A small action-conditioned JEPA learns to predict the next embedding of a top-down view of a maze, given the action taken. Two maps:

- **pillar maze**: a central pillar, so the free space has one loop;
- **U maze**: same size, no loop.

While the model trains, three things can appear in the cloud of embeddings:

1. **position**: a linear probe reads the agent's (x, y) from the embedding;
2. **geometry**: latent distances follow walking distances in the maze (Spearman correlation);
3. **topology**: persistent homology finds the loop (one long H1 bar) around the pillar, and none in the U maze.

In which order do they appear? Does the loop show up before, with, or after a readable position? We know of no prior work that tracks the persistent homology of a JEPA world model during training.

## Approach

- Save checkpoints all along training, for a VICReg-regularized JEPA and for a collapsed variant, on two seeds.
- At each checkpoint, embed a fixed set of frames and measure:
  - persistent homology (ripser) along the cloud, on a k-nearest-neighbour graph distance, sweeping k (a straight-line Rips filtration in 32 dimensions drowns the loop);
  - effective rank (RankMe);
  - a linear probe of the position;
  - Spearman correlation between latent distances and walking distances.
- Normalize the cloud scale before comparing bar lengths: a collapsed model lives at a tiny scale.

CPU or Apple MPS, a few minutes per training run.

## References

- De Melo Costa et al., *Drive vs Decay*, arXiv:2610.02344 (NeurIPS 2026), [code](https://github.com/jose-melo/drive-vs-decay): the early near-collapse phase of JEPA training.
- Garrido et al., *RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank*, arXiv:2210.02885.
- Gardner et al., *Toroidal topology of population activity in grid cells*, Nature 602, 2022: persistent homology of a neural map.
- Ren et al., arXiv:2611.35007: content versus geometry in learned representations.

## Setup

Python and dependencies are managed by [uv](https://docs.astral.sh/uv/) (Python version in `.python-version`).

```bash
uv sync
uv run pytest -q
```

Heavy data (trajectories, checkpoints, embeddings, figures) never goes into git. It lives in the directory named by an environment variable:

```bash
export JEPA_MAZE_TOPOLOGY_DATA=~/data/jepa-maze-topology
```

Planned commands (not available yet):

```bash
uv run python scripts/make_dataset.py   # render both mazes and record trajectories
uv run python scripts/train.py          # train the JEPA, saving checkpoints along the way
uv run python scripts/track.py          # topology, rank, probe and distance curves per checkpoint
```

## How work happens here

One task per branch, worktree and pull request into `main`. Each commit and PR title carries its task id (`topo: … (CU-<id>)`). `main` is protected: squash merge only, the `checks` CI job must pass (`bash tools/ci/checks.sh` runs the same checks locally). Task tracking lives outside the repository.

## Layout

- `src/jepa_maze_topology/`: the Python package
- `scripts/`: entry points
- `tests/`: tests (`uv run pytest`)
- `tools/`: CI, git and task-tracking helpers
