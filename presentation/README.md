# Presentation: when does the loop appear?

The final deck of the jepa-maze-topology mini-project, a text summary of it, and the source papers whose license allows redistribution.

| File | Content |
|---|---|
| [`jepa-maze-topology-deck.pdf`](jepa-maze-topology-deck.pdf) | Final deck, 39 slides, in French. Every slide with a number cites its source in the footer: the task and commit that reproduce it, or the section of the paper. |
| [`papers/de-melo-costa-2026-drive-vs-decay.pdf`](papers/de-melo-costa-2026-drive-vs-decay.pdf) | De Melo Costa et al., *Drive vs. Decay*. CC BY 4.0, unchanged copy of arXiv:2610.02344. |
| [`papers/gardner-2022-toroidal-topology.pdf`](papers/gardner-2022-toroidal-topology.pdf) | Gardner et al., *Toroidal topology of population activity in grid cells*. CC BY 4.0. Change: raster images recompressed to about 130 dpi to keep the file under 5 MB; text and vector content unchanged. |

Not included, because they are under the default arXiv license (non-exclusive license to distribute, which does not allow redistribution by third parties):

- Ren, Wang, Hoang, Kuang, LeCun, *The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps*, arXiv:2611.35007, 2026. <https://arxiv.org/abs/2611.35007>
- Garrido, Balestriero, Najman, LeCun, *RankMe: Assessing the downstream performance of pretrained self-supervised representations by their rank*, ICML 2023, arXiv:2210.02885. <https://arxiv.org/abs/2210.02885>

## The question

A small action-conditioned JEPA learns two top-down mazes. In the **pillar maze** the free space has one loop; the **U maze** has none and serves as the negative control of every measure. While the model trains, three things can appear in its 32-dimensional latent:

- **position**: a linear probe reads (x, y), with R² ≥ 0.5 on held-out trajectories;
- **geometry**: latent distances follow walking distances, Spearman ≥ 0.5;
- **loop**: a long H1 bar that dies when the ring around the pillar is cut, and never shows on the U map.

In which order do they appear, and does topology show up before the other measures? The thresholds were fixed before looking at any curve.

## The papers and their ideas

- **Ren et al. (main paper).** To plan, latent distance must follow progress to the goal (geometry) while position stays readable (content). Stop-gradient and distribution regularizers often give poor geometry. SVReg puts a floor on the standard deviation of the latent along random directions, without stop-gradient; Slow SVReg adds slow channels and a gated residual predictor. On PointMaze U-maze, hard goals: SVReg plans at 96.4 % with geodesic ρ 0.85 and jaggedness J 1.51, against 65.0 %, 0.68 and 5.03 for stop-gradient.
- **Drive vs Decay.** Linearized around collapse, each mode has a drive γ and a decay σ; it escapes collapse when μ = γ / σ > 1, and the number of escaping modes bounds the rank. μ scales as 1/α with the predictor scale α.
- **Gardner et al. 2022.** Persistent homology of grid-cell population activity (7,671 units, 6 modules) finds 1 / 2 / 1 bars in H0 / H1 / H2 above 1,000 time shuffles: a torus.
- **RankMe.** The effective rank of embeddings selects self-supervised hyperparameters without labels, within 0.5 point of a labeled oracle on average. High rank is necessary, not sufficient.
- **Tool.** Persistent homology computed along a k-nearest-neighbour graph, sweeping k, on a cloud normalized for scale.

## What we reproduced

An 8×8 grid with a 2×2 central pillar, and the same block extended to the bottom wall for the U map. 64×64 image, 4-layer conv encoder, 32-d latent, action-conditioned MLP predictor unrolled over 3 steps; 3,000 AdamW steps, 31 log-spaced checkpoints, 2 seeds, 200 trajectories of 100 steps per map. Five variants: collapsed, stop-gradient (sg), VICReg, SVReg and axis-wise SVReg. At each checkpoint: probe, Spearman of distances, RankMe, persistent homology.

## Key numbers, paper against us

| | Paper | Us |
|---|---|---|
| Ren: J, SG / VICReg / SVReg | 5.03 / 1.90 / 1.51 | 3.00 / 2.63 / 1.29 |
| Ren: geodesic ρ, SG / VICReg / SVReg | 0.68 / 0.63 / 0.85 | 0.26 / −0.02 / 0.88 |
| Ren: Slow SVReg | best | not run (no second slow factor) |
| Drive vs Decay: final rank against r_tight | 0.62 to 0.91 | 0.89 to 0.91 (linear JEPA) |
| Drive vs Decay: μ against α | μ ∝ 1/α | slope −1.000 (linear), −3.13 (conv) |
| Drive vs Decay: μ = 1 boundary | sharp | signed μ classifies 95.2 % of 126 linear runs; conv JEPA 61 % |
| RankMe | more rank, better model | negative link during training: Spearman(RankMe, R²) = −0.45 (VICReg), −0.91 (sg) |
| Gardner: shuffle null | 4 bars above all shuffles | the U map passes as well as the pillar |

The main gap with Ren et al.: VICReg loses its global geometry here, spread over about 24 directions (participation ratio 24, against 4.3 for SVReg). Our setting is much smaller: 32 dimensions instead of 128, 3,000 steps instead of 10,000, a linear probe and no planning.

## Extra tests

- **Uniform sampling.** On the true positions, points taken along trajectories give a pillar bar ratio of about 3 and noise bars up to 0.9 on the U; uniform points give about 15 (1.22 against 0.08) and 0.06 to 0.15 on the U.
- **Sector null.** Cut a 30° sector around the centre, 12 times; margin = longest H1 bar over the longest bar of the cut clouds (truth: 13.1). sg and VICReg never beat the longest cut by more than 12 %. SVReg passes at steps 1382 and 1068 (seeds 0 and 1), median margin 10.4, never on the U.
- **Robustness grid** (k from 5 to 40, n from 250 to 2,000, PCA none, 6 or 16): the H1 ratio holds at the same step as the probe or later, except in 3 cells, all at PCA 6. An H1 ratio ≥ 2 also holds on the U map, so it cannot date a loop.
- **Two pillars and torus.** Two-pillar loops appear between steps 637 and 1382, after the probe (step 22). The torus is not learned well in 3,000 steps.
- **kNN shortcuts.** sg and VICReg keep a twisted ring, not a torn one: 8 to 10 % (sg) and 0.9 to 2.6 % (VICReg) of latent 10-NN edges join places far apart on foot, against 0.04 / 0.21 % for SVReg at loop onset.

## Conclusion and contribution

| Method | Position | Geometry | True loop (sector null) |
|---|---|---|---|
| sg | steps 6 to 10 | 10 to 13 | never held (weak peak at steps 15 to 30) |
| VICReg | 13 to 37 | 48 to 104 | never established (margin ≤ 1.11) |
| SVReg, seeds 0 / 1 | 22 / 37 | 37 / 62 | 1382 / 1068 |

**The loop is never born before the readable position.** Position comes first, geometry next, the loop last when it exists at all. Topology does not show before the other measures.

What this brings to a paper on the topology of JEPA latents: a protocol that passes a negative control (uniform points, homology along the kNN graph with a sweep of k, sector null, a map without a hole as a witness), where Gardner's shuffle null and a bar-ratio threshold fail; an order that holds over methods, maps and the whole k × n × PCA grid; a loop that depends on the regularizer (SVReg margin 10.4 against 13.1 for the truth); and indicators not to read alone, RankMe being anti-correlated with a readable position.

## Limits

Two seeds per configuration only. A 32-d latent, 3,000 steps and a small conv encoder, far from the scale of Ren et al. On seed 1, the SVReg margin stays thin (1.15 to 1.19) until step 2317 and is clear only at the last checkpoint; axis-wise SVReg holds the loop on one seed out of two; Slow SVReg was not tested. Drive vs Decay is only qualitative on the conv JEPA, and without planning nothing is said about geometry and planning success.
