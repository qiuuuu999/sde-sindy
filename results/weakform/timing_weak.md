# Timing: weak vs strong form (CPU seconds per single-trajectory resample, median; 10 workers in parallel)

weak: rows + covariance Grams + simulation ("rows") and MIOSR paths with all four rules ("fit"). strong (Oct 19): the sums stage (simulation, sums, stage-1 drift MIOSR; per-trajectory time from the log) and the PASTIS fits with every rule (full path k = 0..12; Lorenz: early stop).

| system | form | resamples | Δt levels | rows / sums (s) | fits (s) | total (s) | MIOSR solves | timeouts |
|---|---|---|---|---|---|---|---|---|
| double_well | weak | 100 | 16 | 93 | 70 | 162 | 1344 | 0 |
| double_well | strong | 100 | 16 | 77 | 48 | 124 | 1359 |  |
| vdp | weak | 100 | 20 | 508 | 483 | 995 | 1592 | 0 |
| vdp | strong | 100 | 20 | 132 | 2949 | 3081 | 4380 |  |
| lorenz | weak | 10 | 6 | 230 | 150353 | 150621 | 1150 | 1081 |
| lorenz | strong | 100 | 20 | 475 | 1117 | 1592 | 3298 |  |
