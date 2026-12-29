# CL_Replay_GDumb

**PAI-SG Phase 11 `GDumb` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| GDumb | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) | from_scratch, S budget | pass | 0.728 | 5 / 5 |

## Method

Class-balanced memory (720), one training run from scratch on the memory only. Reference with the same seed, network and epochs: plain sequential fine-tuning; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Prabhu, Torr & Dokania, GDumb: A simple approach that questions our progress in continual learning, ECCV 2020

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, all 36 classes compete (class-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_gdumb` | 0.728 | 0.163 | 0.173 | 3.617 -> 0.002 | pass |
| 778 | `cl_gdumb_s778` | 0.732 | 0.174 | 0.184 | 3.535 -> 0.003 | pass |
| 779 | `cl_gdumb_s779` | 0.715 | 0.168 | 0.178 | 3.357 -> 0.003 | pass |
| 780 | `cl_gdumb_s780` | 0.718 | 0.157 | 0.167 | 3.568 -> 0.003 | pass |
| 781 | `cl_gdumb_s781` | 0.719 | 0.159 | 0.169 | 3.560 -> 0.002 | pass |

All 5 finished seeds: mean 0.722, range 0.715 - 0.732 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| til | [0.9548, 0.9246, 0.8576, 0.9205, 0.8946, 0.935] |
| cil | [0.7224, 0.6935, 0.6875, 0.8068, 0.694, 0.761] |
| forgetting | 0.1896 |
| ref_forgetting | 0.9777 |
| scenario | CIL |
| ref_sequential | 0.1634 |
| epochs | 15 |
| train_min | 0.3 |
| peak_vram_gb | 0.67 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model gdumb --name cl_gdumb
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
