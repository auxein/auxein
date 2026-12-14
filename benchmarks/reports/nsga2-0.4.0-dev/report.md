# Auxein multi-objective benchmark report: mo-full

## Findings

`NSGA2` (`auxein-nsga2`, its defaults: population 100, offspring 100, binary crowded tournament, simulated binary crossover with η = 15 and probability 0.9, polynomial mutation with η = 20) against pymoo's NSGA-II with the same population, operators and parameters, and against uniform random search. This report adds **DTLZ2 with four and five objectives** to the problems of [the first one](../nsga2-0.3.0-dev/report.md): ZDT1, ZDT2 and ZDT3 (25,000 evaluations) and DTLZ2 with three (30,000, as for four and five), 25 runs each with fixed seeds. The acceptance criteria are those of design doc §11.4, criterion 7.

**Criterion 1: `auxein-nsga2` is not statistically worse than pymoo's NSGA-II on final hypervolume, on any problem: met.** **Criterion 2: it is significantly better than random search on every problem: met** (A₁₂ = 1.00 everywhere).

| Objectives (DTLZ2) | Share of the true front's hypervolume: `auxein-nsga2` | pymoo | random search | A₁₂ against pymoo |
|---|---|---|---|---|
| 3 | 100.4 % | 100.4 % | 41.9 % | 0.81 |
| 4 | 96.0 % | 95.0 % | 42.1 % | 1.00 |
| 5 | 92.3 % | 81.7 % | 42.3 % | 1.00 |

- **The gap with five objectives is the crossover, not a better algorithm.** Ten points are too many for two implementations of one algorithm, so the differences were swapped one at a time. Auxein's SBX is the *unbounded* form with clipping, pymoo's the *bounded* one. pymoo's algorithm with the unbounded form (`configs/mo-sbx.toml`, 25 runs) reaches 96.0 % and 92.8 %, not significantly different from `auxein-nsga2` (Holm p = 0.15 and 0.21); with three objectives it is slightly better than `auxein-nsga2` (0.7949 against 0.7941, A₁₂ = 0.04). Duplicate elimination, children per pair, the share of children that are mutated and the order of ties, changed alone in pymoo, made no visible difference (12 runs each, not committed). Why the bounded form does worse here was not studied, and on other problems it may not.
- **The selection itself agrees.** On 800 pools of 200 points with two to five objectives, the fronts are the same as those of pymoo's non-dominated sorting, and so are the crowding distances in every front of more than one member.
- **Selection pressure does fall as objectives grow**, as is known of NSGA-II: the same budget gives 96 % of the front's hypervolume with four objectives and 92 % with five. It is still far from random search.
- **The shares of different problems are not measured alike.** The hypervolume of the true front is that of a dense sample up to three objectives (hence 100.4 %) and the exact value with four and five, where a sample of thousands of points misses a tenth of it.
- **Nothing was tuned.** The budget and parameters of the new problems are those of DTLZ2 in the first report. NSGA-II itself is unchanged since, and the 300 runs of the first report are reproduced exactly here (apart from wall time); its findings on ZDT and on DTLZ2 with three objectives stand.

**Cost.** Median wall time of a run, which includes the harness's archive and indicators, on 12 cores: on DTLZ2 with three, four and five objectives `auxein-nsga2` takes 8.1, 12.4 and 9.2 s and pymoo 4.8, 5.3 and 3.0 s; on ZDT 1.6 to 2.1 s and 1.0 s. Auxein is 1.6 to 3 times slower. Part of it is the larger non-dominated set that it finds (with five objectives 5,883 points against 2,695), which both the driver's Pareto archive and the harness's compare every new point with; how much was not measured. It is time around the evaluations, which are nearly free here, so it matters little when one is expensive.

## 1. Hypervolume against evaluations

Median and interquartile band over runs, as a share of the hypervolume of the true front.

![zdt1](hypervolume-zdt1.png)

![zdt2](hypervolume-zdt2.png)

![zdt3](hypervolume-zdt3.png)

![dtlz2](hypervolume-dtlz2.png)

![dtlz2-4](hypervolume-dtlz2-4.png)

![dtlz2-5](hypervolume-dtlz2-5.png)

## 2. Final fronts

The non-dominated set of the first run of every algorithm, against the true front.

![zdt1](fronts-zdt1.png)

![zdt2](fronts-zdt2.png)

![zdt3](fronts-zdt3.png)

![dtlz2](fronts-dtlz2.png)

![dtlz2-4](fronts-dtlz2-4.png)

![dtlz2-5](fronts-dtlz2-5.png)

## 3. Summary

### zdt1

| Algorithm | Final hypervolume, median [IQR] | Share of the true front's hypervolume | IGD+, median [IQR] | Non-dominated points, median |
|---|---|---|---|---|
| auxein-nsga2 | 0.8754 [0.8753, 0.8756] | 99.9% | 6.91e-04 [5.89e-04, 7.69e-04] | 1334 |
| pymoo-nsga2 | 0.8748 [0.8747, 0.8749] | 99.8% | 1.01e-03 [9.69e-04, 1.11e-03] | 1210 |
| random-search | 0.0000 [0.0000, 0.0000] | 0.0% | 1.64 [1.58, 1.7] | 24 |

### zdt2

| Algorithm | Final hypervolume, median [IQR] | Share of the true front's hypervolume | IGD+, median [IQR] | Non-dominated points, median |
|---|---|---|---|---|
| auxein-nsga2 | 0.5420 [0.5419, 0.5421] | 99.9% | 6.67e-04 [6.10e-04, 7.24e-04] | 1285 |
| pymoo-nsga2 | 0.5410 [0.5408, 0.5412] | 99.7% | 1.19e-03 [1.11e-03, 1.29e-03] | 1052 |
| random-search | 0.0000 [0.0000, 0.0000] | 0.0% | 2.8 [2.73, 2.87] | 12 |

### zdt3

| Algorithm | Final hypervolume, median [IQR] | Share of the true front's hypervolume | IGD+, median [IQR] | Non-dominated points, median |
|---|---|---|---|---|
| auxein-nsga2 | 1.0256 [1.0255, 1.0257] | 99.9% | 3.48e-04 [3.15e-04, 3.84e-04] | 1195 |
| pymoo-nsga2 | 1.0249 [1.0248, 1.0252] | 99.9% | 5.26e-04 [4.70e-04, 5.58e-04] | 1104 |
| random-search | 0.0000 [0.0000, 0.0000] | 0.0% | 1.42 [1.32, 1.47] | 28 |

### dtlz2

| Algorithm | Final hypervolume, median [IQR] | Share of the true front's hypervolume | IGD+, median [IQR] | Non-dominated points, median |
|---|---|---|---|---|
| auxein-nsga2 | 0.7941 [0.7939, 0.7943] | 100.4% | 5.56e-03 [5.45e-03, 5.63e-03] | 7168 |
| pymoo-nsga2 | 0.7937 [0.7935, 0.7940] | 100.4% | 5.82e-03 [5.67e-03, 5.93e-03] | 7526 |
| random-search | 0.3317 [0.3243, 0.3464] | 41.9% | 0.198 [0.192, 0.205] | 238 |

### dtlz2-4

| Algorithm | Final hypervolume, median [IQR] | Share of the true front's hypervolume | IGD+, median [IQR] | Non-dominated points, median |
|---|---|---|---|---|
| auxein-nsga2 | 1.1089 [1.1075, 1.1100] | 96.0% | 0.0217 [0.0209, 0.022] | 9525 |
| pymoo-nsga2 | 1.0980 [1.0963, 1.1004] | 95.0% | 0.0279 [0.0268, 0.0286] | 7571 |
| random-search | 0.4861 [0.4700, 0.4953] | 42.1% | 0.264 [0.26, 0.269] | 831 |

### dtlz2-5

| Algorithm | Final hypervolume, median [IQR] | Share of the true front's hypervolume | IGD+, median [IQR] | Non-dominated points, median |
|---|---|---|---|---|
| auxein-nsga2 | 1.3344 [1.3276, 1.3441] | 92.3% | 0.0619 [0.0577, 0.0659] | 5883 |
| pymoo-nsga2 | 1.1810 [1.1410, 1.2161] | 81.7% | 0.124 [0.111, 0.14] | 2695 |
| random-search | 0.6123 [0.5941, 0.6242] | 42.3% | 0.325 [0.317, 0.332] | 1708 |

## 4. Statistical comparison

### zdt1

| auxein-nsga2 vs | median hypervolume (auxein-nsga2) | median hypervolume (other) | A12 | p | p (Holm) | Reading |
|---|---|---|---|---|---|---|
| pymoo-nsga2 | 0.8754 | 0.8748 | 1.00 | 2e-09 | 2e-09 | auxein-nsga2 better, large effect |
| random-search | 0.8754 | 0.0000 | 1.00 | 9.7e-11 | 1.9e-10 | auxein-nsga2 better, large effect |

### zdt2

| auxein-nsga2 vs | median hypervolume (auxein-nsga2) | median hypervolume (other) | A12 | p | p (Holm) | Reading |
|---|---|---|---|---|---|---|
| pymoo-nsga2 | 0.5420 | 0.5410 | 1.00 | 1.4e-09 | 1.4e-09 | auxein-nsga2 better, large effect |
| random-search | 0.5420 | 0.0000 | 1.00 | 9.7e-11 | 1.9e-10 | auxein-nsga2 better, large effect |

### zdt3

| auxein-nsga2 vs | median hypervolume (auxein-nsga2) | median hypervolume (other) | A12 | p | p (Holm) | Reading |
|---|---|---|---|---|---|---|
| pymoo-nsga2 | 1.0256 | 1.0249 | 0.95 | 5.5e-08 | 5.5e-08 | auxein-nsga2 better, large effect |
| random-search | 1.0256 | 0.0000 | 1.00 | 1.4e-10 | 2.8e-10 | auxein-nsga2 better, large effect |

### dtlz2

| auxein-nsga2 vs | median hypervolume (auxein-nsga2) | median hypervolume (other) | A12 | p | p (Holm) | Reading |
|---|---|---|---|---|---|---|
| pymoo-nsga2 | 0.7941 | 0.7937 | 0.81 | 0.0002 | 0.0002 | auxein-nsga2 better, large effect |
| random-search | 0.7941 | 0.3317 | 1.00 | 1.4e-09 | 2.8e-09 | auxein-nsga2 better, large effect |

### dtlz2-4

| auxein-nsga2 vs | median hypervolume (auxein-nsga2) | median hypervolume (other) | A12 | p | p (Holm) | Reading |
|---|---|---|---|---|---|---|
| pymoo-nsga2 | 1.1089 | 1.0980 | 1.00 | 1.4e-09 | 2.8e-09 | auxein-nsga2 better, large effect |
| random-search | 1.1089 | 0.4861 | 1.00 | 1.4e-09 | 2.8e-09 | auxein-nsga2 better, large effect |

### dtlz2-5

| auxein-nsga2 vs | median hypervolume (auxein-nsga2) | median hypervolume (other) | A12 | p | p (Holm) | Reading |
|---|---|---|---|---|---|---|
| pymoo-nsga2 | 1.3344 | 1.1810 | 1.00 | 1.4e-09 | 2.8e-09 | auxein-nsga2 better, large effect |
| random-search | 1.3344 | 0.6123 | 1.00 | 1.4e-09 | 2.8e-09 | auxein-nsga2 better, large effect |

## 5. Acceptance

- PASS: zdt1: `auxein-nsga2` is not significantly worse than pymoo's NSGA-II on final hypervolume (A12 = 1.00, Holm p = 2e-09)
- PASS: zdt1: `auxein-nsga2` is significantly better than random search on final hypervolume (A12 = 1.00, Holm p = 1.9e-10)
- PASS: zdt2: `auxein-nsga2` is not significantly worse than pymoo's NSGA-II on final hypervolume (A12 = 1.00, Holm p = 1.4e-09)
- PASS: zdt2: `auxein-nsga2` is significantly better than random search on final hypervolume (A12 = 1.00, Holm p = 1.9e-10)
- PASS: zdt3: `auxein-nsga2` is not significantly worse than pymoo's NSGA-II on final hypervolume (A12 = 0.95, Holm p = 5.5e-08)
- PASS: zdt3: `auxein-nsga2` is significantly better than random search on final hypervolume (A12 = 1.00, Holm p = 2.8e-10)
- PASS: dtlz2: `auxein-nsga2` is not significantly worse than pymoo's NSGA-II on final hypervolume (A12 = 0.81, Holm p = 0.0002)
- PASS: dtlz2: `auxein-nsga2` is significantly better than random search on final hypervolume (A12 = 1.00, Holm p = 2.8e-09)
- PASS: dtlz2-4: `auxein-nsga2` is not significantly worse than pymoo's NSGA-II on final hypervolume (A12 = 1.00, Holm p = 2.8e-09)
- PASS: dtlz2-4: `auxein-nsga2` is significantly better than random search on final hypervolume (A12 = 1.00, Holm p = 2.8e-09)
- PASS: dtlz2-5: `auxein-nsga2` is not significantly worse than pymoo's NSGA-II on final hypervolume (A12 = 1.00, Holm p = 2.8e-09)
- PASS: dtlz2-5: `auxein-nsga2` is significantly better than random search on final hypervolume (A12 = 1.00, Holm p = 2.8e-09)

## 6. Methodology

- **Config**: `mo-full`, commit `62a09825da`, run at 2026-12-13T22:08:24+00:00 on 12 worker processes.
- **Software**: Python 3.12.13, auxein 0.3.3, numpy 2.5.3, pymoo 0.6.2, scipy 1.18.1.
- **Machine**: Apple M4 Pro (12 logical CPUs), macOS-15.8.3-arm64-arm-64bit.
- **Budget** (fitness evaluations per run, counted outside the algorithms by `MOCountingObjective`): zdt1: 25,000, zdt2: 25,000, zdt3: 25,000, dtlz2: 30,000, dtlz2-4: 30,000, dtlz2-5: 30,000. The initial population counts and a partial generation is fine. Progress is always against evaluations.
- **Runs and seeds**: 25 runs per problem and algorithm; run k uses seed 0 + k. The problems have no instances: runs differ by the seed of the algorithm alone.
- **What is measured**: the **non-dominated set of everything a run has evaluated so far** (an archive kept by the harness, not the algorithm's population). The **hypervolume** of that set against a fixed reference point (1.1 times the nadir point of the true front, componentwise) is the main indicator (higher is better), and **IGD+** to a dense sample of the true front the secondary one (lower is better). Both are computed with pymoo's `HV` and `IGDPlus`. Hypervolume is also shown as a share of the hypervolume of the true front itself (the same dense sample), so that 100% is a perfect front (it can exceed it by a hair: the sample of the true front is finite, and a front of thousands of points covers slightly more). With four and five objectives a sample of the front is too coarse for that, so its hypervolume is the exact one. Traces are recorded at about 20 log-spaced evaluation counts per decade.
- **Statistics**: two-sided Mann-Whitney U on the final hypervolume of the reference (`auxein-nsga2`) against every other algorithm, with Holm correction over the comparisons of each problem. A12 is the probability that a run of the reference ends with a *higher* hypervolume than a run of the other algorithm (ties count half). Effect size labels follow Vargha and Delaney (negligible below |A12 − 0.5| = 0.06, small below 0.14, medium below 0.21, large above). Significance level 0.05.
- **Algorithms**:
  - `auxein-nsga2` (adapter `auxein_nsga2`): `{"population_size": 100, "offspring_size": 100, "crossover_probability": 0.9, "sbx_eta": 15, "mutation_eta": 20}`
  - `pymoo-nsga2` (adapter `pymoo_nsga2`): `{"population_size": 100, "offspring_size": 100, "crossover_probability": 0.9, "sbx_eta": 15, "mutation_eta": 20}`
  - `random-search` (adapter `mo_random_search`): `{}`
- **Differences from pymoo's NSGA-II that the parameters do not remove**: Auxein's simulated binary crossover is the *unbounded* form (children may leave the box and are clipped back by the bounds repair), pymoo's is the *bounded* form of Deb's code; pymoo eliminates duplicate offspring and Auxein does not; Auxein makes one child per pair of parents and pymoo two; pymoo mutates a child with probability 0.9 (the default of its `PM`) and Auxein always (in both, each variable then with probability 1/d); members with equal crowding distances are ordered by age in Auxein and at random in pymoo.

### Problems

| Problem | Objectives, variables | Front | Reference point for hypervolume |
|---|---|---|---|
| zdt1 | 2, 30 in [0, 1] | convex, `f2 = 1 − √f1` | (1.1, 1.1) |
| zdt2 | 2, 30 in [0, 1] | concave, `f2 = 1 − f1²` | (1.1, 1.1) |
| zdt3 | 2, 30 in [0, 1] | five disconnected pieces of `f2 = 1 − √f1 − f1 sin(10π f1)` | (1.1 × 0.8518, 1.1 × 1) |
| dtlz2 | 3, 12 in [0, 1] | the positive octant of the unit sphere | (1.1, 1.1, 1.1) |
| dtlz2-4 | 4, 13 in [0, 1] | the part of the unit sphere in R⁴ with no negative coordinate | 1.1 in every objective |
| dtlz2-5 | 5, 14 in [0, 1] | the same in R⁵ | 1.1 in every objective |

### Reproducing

```
uv run --group bench python -m benchmarks run --config benchmarks/configs/mo-full.toml
uv run --group bench python -m benchmarks report <results-dir>
```

The same config, commit and seeds give identical `runs.jsonl` contents, except for the `wall_time` fields.
