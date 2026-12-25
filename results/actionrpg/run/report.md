# stratarena run: actionrpg

Problem: `actionrpg (jobs_per_process=2, mode=pieces, processes=8, react=0.27, situations=C,D,E,G,H)`.

Seed `2026`, 3 generations of 14 strategies, 30 held-out instances. stratarena 0.1.0, Python 3.12.16, NumPy 2.5.4.

Reproduce with `stratarena run --config config.yaml` (config saved next to this file).

Higher scores are better.

## Champion

`g2-c04`, child of hand-tuned, g1-c07

| Parameter | Value |
|---|---|
| stand | 1.8431 |
| shy | 0.4917 |
| margin | 0.3205 |
| lead | 0.1909 |
| safe | 0.2389 |
| wait | 0.2077 |
| roll | 0.1696 |
| pull | 0.1445 |
| crowd | 0.2134 |
| crowd_far | 3.0724 |
| leave | 0.4851 |
| stop | 0.5751 |
| near | 1.0221 |
| weak | 2.3649 |
| far_kind | 4.3516 |
| big | -0.3707 |
| dizzy | 2.2929 |
| helpers | -2.8417 |
| heal | 0.4502 |
| whirl | 2.0248 |
| leap | 1.6227 |
| leap_out | 0.6125 |
| ult_hp | 0.9403 |
| ult_many | 1.2055 |
| dash | 0.1108 |
| lane | 0.3457 |
| wind | 0.0000 |

## Training, by generation

Train: mean over that generation's arena instances (new every round, so not comparable across generations), with 95% bootstrap interval. Tracking: the same generation champion on a fixed set of 5 instances that never influences selection, comparable across generations.

| Gen | Rounds | Champion | Train mean [95% CI] | Tracking mean | Finalists |
|---|---|---|---|---|---|
| 0 | 4 | `hand-tuned` | 1.3564 [1.3082, 1.4085] | 1.2435 | `hand-tuned`, `g0-r02`, `g0-r01` |
| 1 | 4 | `g1-c07` | 1.4208 [1.3646, 1.4751] | 1.2994 | `g1-c07`, `hand-tuned`, `g0-r02` |
| 2 | 4 | `g2-c04` | 1.3788 [1.3302, 1.4342] | 1.3184 | `g2-c04`, `g2-c01`, `g2-c06` |

## Held-out validation

Instances never used during the search. Δ is the paired difference to the champion (positive means better than the champion), with 95% bootstrap interval.

| Strategy | Kind | Train mean | Held-out mean [95% CI] | Δ vs champion [95% CI] |
|---|---|---|---|---|
| `g2-c06` | finalist | 1.3740 | 1.3754 [1.3323, 1.4171] | +0.0033 [-0.0283, +0.0346] |
| `g2-c04` | finalist | 1.3788 | 1.3721 [1.3248, 1.4170] | +0.0000 [+0.0000, +0.0000] |
| `g2-c01` | finalist | 1.3770 | 1.3634 [1.3172, 1.4097] | -0.0087 [-0.0399, +0.0229] |
| `hand-tuned` | baseline | — | 1.3467 [1.2993, 1.3921] | -0.0254 [-0.0565, +0.0101] |
| `scripted-expert` | baseline | — | 0.3283 [0.2354, 0.4244] | -1.0438 [-1.1381, -0.9492] |
| `slow-hand` | baseline | — | 0.2994 [0.2434, 0.3560] | -1.0726 [-1.1364, -1.0112] |
| `scripted-roller` | baseline | — | 0.2170 [0.1440, 0.2949] | -1.1551 [-1.2387, -1.0694] |

Generalization gap (train - held-out) for the champion: +0.0068. Champion's held-out rank among finalists: 2. No sign of overfitting: the champion's training mean is within or below its held-out interval.

## Evolution

![Score by generation](evolution.png)
