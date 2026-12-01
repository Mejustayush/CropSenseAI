# PEFT Method Comparison (buffer_0m)

Dataset **dacia** | 2 models | ranks [4] | shots [20] | 3 runs | RUN_ID `20260809_230118`

All four methods share one training function, one fold definition and one selection rule (support set only), so differences are attributable to the method alone.

## terramind — temporal

| Rank | Shots | lora | fisher_dora |
|---:|---:|---:|---:|
| 4 | 20 | 90.59% | 94.88% |

## terramind — spatial

| Rank | Shots | lora | fisher_dora |
|---:|---:|---:|---:|
| 4 | 20 | 92.72% | 94.53% |

## croma — temporal

| Rank | Shots | lora | fisher_dora |
|---:|---:|---:|---:|
| 4 | 20 | 82.58% | 90.52% |

## croma — spatial

| Rank | Shots | lora | fisher_dora |
|---:|---:|---:|---:|
| 4 | 20 | 85.75% | 90.47% |
