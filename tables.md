
## Model scale sweep (T=512), test PPL, mean ± std

| Model | tiny | small | medium |
|---|---|---|---|
| Transformer | 186.29 | 134.83 ± 1.36 | 114.11 |
| GRU | 124.43 | 88.17 ± 0.61 | 84.62 |
| StateLeaky | 175.76 | 137.07 ± 0.85 | 121.43 |
| ComplexStateLeaky | 203.15 | 155.59 ± 0.57 | 134.66 |
| SecondOrderStateLeaky | 192.86 | 144.61 ± 1.58 | 130.75 |

Scaling slope d log(PPL) / d log(N):
  Transformer              -0.223
  GRU                      -0.180
  StateLeaky               -0.168
  ComplexStateLeaky        -0.187
  SecondOrderStateLeaky    -0.178

## Context sweep (Small), test PPL

| Model | T=128 | T=256 | T=512 | T=1024 | T=2048 |
|---|---|---|---|---|---|
| Transformer | 114.54 ± 2.61 | 119.33 ± 2.50 | 134.83 ± 1.36 | 150.02 ± 1.21 | 171.84 ± 0.83 |
| GRU | 90.85 ± 0.55 | 89.43 ± 0.27 | 88.17 ± 0.61 | 87.73 ± 0.36 | 87.65 ± 0.10 |
| StateLeaky | 134.32 ± 1.23 | 134.68 ± 1.09 | 137.07 ± 0.85 | 141.16 ± 1.35 | 144.01 ± 2.58 |
| ComplexStateLeaky | 147.20 ± 1.02 | 151.81 ± 0.55 | 155.59 ± 0.57 | 160.71 ± 0.25 | 165.66 ± 0.57 |
| SecondOrderStateLeaky | 142.88 ± 0.44 | 144.96 ± 0.73 | 144.61 ± 1.58 | 149.43 ± 0.64 | 153.29 ± 1.83 |

## Small, T=512: sparsity and energy

| Model | PPL | Firing rate r | Sparsity S | Energy nJ/token |
|---|---|---|---|---|
| Transformer | 134.83 | - | - | 34970 |
| GRU | 88.17 | - | - | 31946 |
| StateLeaky | 137.07 | 0.404 | 0.596 | 30301 |
| ComplexStateLeaky | 155.59 | 0.390 | 0.610 | 30303 |
| SecondOrderStateLeaky | 144.61 | 0.369 | 0.631 | 28604 |

## Ablations (Small), test PPL

| Model | Variant | T | Test PPL | Sparsity |
|---|---|---|---|---|
| ComplexStateLeaky | log | 128 | 147.20 ± 1.02 | 0.679 |
| ComplexStateLeaky | log | 256 | 151.81 ± 0.55 | 0.639 |
| ComplexStateLeaky | log | 512 | 155.59 ± 0.57 | 0.610 |
| ComplexStateLeaky | uniform | 512 | 156.58 ± 1.50 | 0.676 |
| ComplexStateLeaky | zero | 512 | 135.97 ± 0.84 | 0.599 |
| ComplexStateLeaky | log | 1024 | 160.71 ± 0.25 | 0.607 |
| ComplexStateLeaky | uniform | 1024 | 163.27 ± 4.05 | 0.675 |
| ComplexStateLeaky | zero | 1024 | 141.13 ± 1.53 | 0.588 |
| ComplexStateLeaky | log | 2048 | 165.66 ± 0.57 | 0.610 |
| SecondOrderStateLeaky | dual | 128 | 142.88 ± 0.44 | 0.644 |
| SecondOrderStateLeaky | dual | 256 | 144.96 ± 0.73 | 0.629 |
| SecondOrderStateLeaky | cascade | 512 | 176.20 ± 2.56 | 0.468 |
| SecondOrderStateLeaky | dual | 512 | 144.61 ± 1.58 | 0.631 |
| SecondOrderStateLeaky | single | 512 | 152.68 ± 3.91 | 0.557 |
| SecondOrderStateLeaky | cascade | 1024 | 176.73 ± 1.53 | 0.475 |
| SecondOrderStateLeaky | dual | 1024 | 149.43 ± 0.64 | 0.627 |
| SecondOrderStateLeaky | single | 1024 | 157.68 ± 2.30 | 0.546 |
| SecondOrderStateLeaky | dual | 2048 | 153.29 ± 1.83 | 0.640 |

Figures and summary.csv written to figures/
