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
