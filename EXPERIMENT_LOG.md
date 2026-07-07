# Neuron Instance Segmentation Experiment Log

Date: 2026-06-18  
Workspace: `/home/usr1201/neuron_seg`  
Task: synthetic FlyCircuit brain neuron instance segmentation on `leakage_safe_1_20000`.

## 1. 本次訓練目標

目標是用 100 個新生成的 synthetic brain 訓練/評估 neuron instance segmentation pipeline，先跑出可視化與量化結果給教授看，再針對目前主要錯誤做改善。

目前任務重點：

- 最終任務是 **instance segmentation**，不是 semantic segmentation。
- 輸入是 synthetic brain 3D volume。
- 輸出是 3D instance label volume，可視覺化分析。
- 使用 synthetic labels 做 supervised training。
- 目前只處理 `.nii.gz`，暫不處理 `.am`。
- 暫不考慮「9 那種圖」或真實資料 ground truth。

目前模型輸出不是直接預測 instance id，而是：

- foreground probability
- local affinity probability
- 後處理用 threshold + connected components 產生 instance labels

主要想改善的問題：

- 接觸區域 neuron 容易被切錯。
- full-volume 評估顯示主要錯誤偏向 **split / over-segmentation**，merge 是次要問題。
- 希望提高 precision、降低 split，同時不要犧牲太多 recall。

## 2. 資料與模型設定

資料 cache:

```text
cache/leakage_safe_1_20000
```

主要模型:

```text
AffinityUNet3D
base_channels: 16
dropout: 0.1
patch_size: [96, 96, 96]
batch_size: 2
AMP: true
```

主要評估方式:

- full-volume sliding-window inference
- `foreground_threshold`
- `affinity_threshold`
- `min_instance_size`
- instance matching at IoU 0.5 and 0.75
- voxel-level metrics
- PQ / AJI
- split / merge count

## 3. 使用的 Config / Checkpoint / Output Dir

### Baseline 50 epoch

Config:

```text
configs/100brain.yaml
```

Training output:

```text
runs/100brain
```

Checkpoint:

```text
runs/100brain/best.pt
runs/100brain/latest.pt
```

重要 config:

```yaml
seed: 42
data:
  cache_dir: cache/leakage_safe_1_20000
  train_samples_per_epoch: 1600
  val_samples_per_epoch: 400
  foreground_probability: 0.55
  contact_probability: 0.30
loss:
  foreground_pos_weight: 4.0
  affinity_negative_weight: 2.0
  affinity_bce_weight: 1.0
  affinity_dice_weight: 0.5
training:
  epochs: 50
  learning_rate: 0.0003
inference:
  foreground_threshold: 0.5
  affinity_threshold: 0.4
  min_instance_size: 1500
```

Full-volume reports:

```text
reports/100brain-full-val
reports/100brain-full-test
```

### Baseline threshold tuning

Tuning output:

```text
reports/100brain-val-roi-precision-tuning
```

Best ROI threshold:

```text
foreground_threshold: 0.6
affinity_threshold: 0.35
min_instance_size: 1500
```

Full-volume reports:

```text
reports/100brain-full-val-aff035
reports/100brain-full-test-aff035
```

### Contact-heavy fine-tune 20 epoch

Config:

```text
configs/100brain_contact_finetune.yaml
```

Training output:

```text
runs/100brain_contact_finetune
```

Init checkpoint:

```text
runs/100brain/best.pt
```

Checkpoint:

```text
runs/100brain_contact_finetune/best.pt
runs/100brain_contact_finetune/latest.pt
```

重要 config:

```yaml
seed: 43
data:
  cache_dir: cache/leakage_safe_1_20000
  train_samples_per_epoch: 2400
  val_samples_per_epoch: 400
  foreground_probability: 0.45
  contact_probability: 0.45
loss:
  foreground_pos_weight: 4.0
  affinity_negative_weight: 1.5
  affinity_bce_weight: 1.2
  affinity_dice_weight: 1.0
training:
  epochs: 20
  learning_rate: 0.0001
  init_checkpoint: runs/100brain/best.pt
inference:
  foreground_threshold: 0.55
  affinity_threshold: 0.4
  min_instance_size: 1500
```

Reports:

```text
reports/100brain-contact-finetune-val-roi-tuning
reports/100brain-contact-finetune-full-val
reports/100brain-contact-finetune-full-test
```

### Contact-heavy plus20

User command used one more 20 epoch run from the previous fine-tune best checkpoint.

Generated config:

```text
runs/100brain_contact_finetune_plus20/config.yaml
```

Training output:

```text
runs/100brain_contact_finetune_plus20
```

Init checkpoint:

```text
runs/100brain_contact_finetune/best.pt
```

Checkpoint:

```text
runs/100brain_contact_finetune_plus20/best.pt
runs/100brain_contact_finetune_plus20/latest.pt
```

Reports:

```text
reports/100brain-contact-finetune-plus20-full-val
reports/100brain-contact-finetune-plus20-full-test
```

Important note:

```text
--init-checkpoint reloads model weights only.
It does not resume optimizer/scheduler state like --resume.
```

So plus20 is a new 20 epoch training run initialized from `runs/100brain_contact_finetune/best.pt`, not a strict epoch 21-40 continuation.

## 4. 跑過的主要 Commands

### Baseline threshold tuning

```bash
scripts/tune_postprocessing.py \
  --config runs/100brain/config.yaml \
  --checkpoint runs/100brain/best.pt \
  --all-cases \
  --foreground-thresholds 0.55,0.6,0.65,0.7 \
  --affinity-thresholds 0.15,0.2,0.25,0.3,0.35,0.4 \
  --min-instance-sizes 1500,3000,5000,8000 \
  --output-dir reports/100brain-val-roi-precision-tuning
```

### Baseline full-volume evaluation, threshold `affinity=0.35`

```bash
/home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/evaluate.py \
  --config runs/100brain/config.yaml \
  --checkpoint runs/100brain/best.pt \
  --split val \
  --all-cases \
  --full-volume \
  --foreground-threshold 0.6 \
  --affinity-threshold 0.35 \
  --min-instance-size 1500 \
  --no-save-probability \
  --output-dir reports/100brain-full-val-aff035
```

```bash
/home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/evaluate.py \
  --config runs/100brain/config.yaml \
  --checkpoint runs/100brain/best.pt \
  --split test \
  --all-cases \
  --full-volume \
  --foreground-threshold 0.6 \
  --affinity-threshold 0.35 \
  --min-instance-size 1500 \
  --no-save-probability \
  --output-dir reports/100brain-full-test-aff035
```

### Contact-heavy fine-tune 20 epoch

```bash
/usr/bin/time -v /home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/train.py \
  --config configs/100brain_contact_finetune.yaml \
  2>&1 | tee runs/100brain-contact-finetune-console.log
```

This run completed normally.

Elapsed:

```text
1:13:11
```

### Contact-heavy ROI threshold tuning

```bash
/usr/bin/time -v /home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/tune_postprocessing.py \
  --config runs/100brain_contact_finetune/config.yaml \
  --checkpoint runs/100brain_contact_finetune/best.pt \
  --all-cases \
  --foreground-thresholds 0.55,0.6,0.65 \
  --affinity-thresholds 0.25,0.3,0.35,0.4,0.45 \
  --min-instance-sizes 1500,3000 \
  --output-dir reports/100brain-contact-finetune-val-roi-tuning
```

Best ROI threshold:

```text
foreground_threshold: 0.55
affinity_threshold: 0.4
min_instance_size: 1500
```

### Contact-heavy full-volume evaluation

```bash
/usr/bin/time -v /home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/evaluate.py \
  --config runs/100brain_contact_finetune/config.yaml \
  --checkpoint runs/100brain_contact_finetune/best.pt \
  --split val \
  --all-cases \
  --full-volume \
  --foreground-threshold 0.55 \
  --affinity-threshold 0.4 \
  --min-instance-size 1500 \
  --no-save-probability \
  --output-dir reports/100brain-contact-finetune-full-val
```

```bash
/usr/bin/time -v /home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/evaluate.py \
  --config runs/100brain_contact_finetune/config.yaml \
  --checkpoint runs/100brain_contact_finetune/best.pt \
  --split test \
  --all-cases \
  --full-volume \
  --foreground-threshold 0.55 \
  --affinity-threshold 0.4 \
  --min-instance-size 1500 \
  --no-save-probability \
  --output-dir reports/100brain-contact-finetune-full-test
```

Elapsed:

```text
val:  11:30.19
test: 11:07.02
```

### Plus20 training

User-provided command:

```bash
mkdir -p runs/100brain_contact_finetune_plus20 && \
/usr/bin/time -v /home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/train.py \
  --config configs/100brain_contact_finetune.yaml \
  --init-checkpoint runs/100brain_contact_finetune/best.pt \
  --epochs 20 \
  --output-dir runs/100brain_contact_finetune_plus20 \
  2>&1 | tee runs/100brain_contact_finetune_plus20/console.log
```

Observed files:

```text
runs/100brain_contact_finetune_plus20/history.csv
runs/100brain_contact_finetune_plus20/best.pt
runs/100brain_contact_finetune_plus20/latest.pt
runs/100brain_contact_finetune_plus20/config.yaml
runs/100brain_contact_finetune_plus20/dataset_manifest.json
```

`console.log` was not found in the output directory during inspection, but the checkpoints and `history.csv` exist, so training completed.

### Plus20 full-volume evaluation

```bash
/usr/bin/time -v /home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/evaluate.py \
  --config runs/100brain_contact_finetune_plus20/config.yaml \
  --checkpoint runs/100brain_contact_finetune_plus20/best.pt \
  --split val \
  --all-cases \
  --full-volume \
  --foreground-threshold 0.55 \
  --affinity-threshold 0.4 \
  --min-instance-size 1500 \
  --no-save-probability \
  --output-dir reports/100brain-contact-finetune-plus20-full-val
```

```bash
/usr/bin/time -v /home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/evaluate.py \
  --config runs/100brain_contact_finetune_plus20/config.yaml \
  --checkpoint runs/100brain_contact_finetune_plus20/best.pt \
  --split test \
  --all-cases \
  --full-volume \
  --foreground-threshold 0.55 \
  --affinity-threshold 0.4 \
  --min-instance-size 1500 \
  --no-save-probability \
  --output-dir reports/100brain-contact-finetune-plus20-full-test
```

Elapsed:

```text
val:  13:33.98
test: 13:12.47
```

### Verification

```bash
/home/usr1201/miniconda3/envs/neuron-seg/bin/pytest
```

Result:

```text
6 passed
```

## 5. Training Metrics

Patch-level metrics from `history.csv`.

| run | rows | best epoch | best val_loss | best val_fg_f1 | best val_aff_f1 | last epoch | last val_loss | last val_fg_f1 | last val_aff_f1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline50 | 50 | 42 | 0.364595 | 0.924104 | 0.919796 | 49 | 0.364698 | 0.924605 | 0.919186 |
| ft20 | 20 | 16 | 0.466087 | 0.925578 | 0.922668 | 19 | 0.466204 | 0.925101 | 0.923129 |
| plus20 | 20 | 16 | 0.460241 | 0.926547 | 0.923835 | 19 | 0.460464 | 0.926161 | 0.924213 |

Interpretation:

- plus20 improves patch-level `val_loss` compared with ft20: `0.466087 -> 0.460241`.
- plus20 also improves patch-level foreground/affinity F1 slightly.
- The improvement is small, so full-volume instance evaluation is required before claiming better segmentation.

## 6. Full-Volume Instance Metrics

Mean metrics over 10 cases per split.

| run | voxel_f1 | P@0.5 | R@0.5 | F1@0.5 | P@0.75 | R@0.75 | F1@0.75 | PQ@0.5 | AJI | pred_count | split | merge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val baseline | 0.902543 | 0.760088 | 0.826557 | 0.791107 | 0.516800 | 0.561501 | 0.537665 | 0.628208 | 0.627916 | 100.900000 | 13.500000 | 7.400000 |
| val threshold_aff035 | 0.904565 | 0.765018 | 0.822299 | 0.791864 | 0.529591 | 0.568948 | 0.548052 | 0.631414 | 0.619127 | 99.700000 | 12.800000 | 7.800000 |
| val ft20 | 0.906973 | 0.766812 | 0.817841 | 0.790856 | 0.545184 | 0.581095 | 0.562106 | 0.633788 | 0.626828 | 98.900000 | 12.700000 | 7.900000 |
| val plus20 | 0.908306 | 0.777199 | 0.818761 | 0.796803 | 0.547098 | 0.576258 | 0.560849 | 0.637530 | 0.620380 | 97.700000 | 12.900000 | 8.400000 |
| test baseline | 0.899991 | 0.735582 | 0.827457 | 0.778001 | 0.532107 | 0.598639 | 0.562833 | 0.623303 | 0.639180 | 102.300000 | 13.400000 | 7.500000 |
| test threshold_aff035 | 0.902182 | 0.739376 | 0.818685 | 0.776114 | 0.532715 | 0.589766 | 0.559160 | 0.622131 | 0.617936 | 100.700000 | 12.900000 | 8.000000 |
| test ft20 | 0.905014 | 0.732039 | 0.800963 | 0.764082 | 0.542377 | 0.594375 | 0.566544 | 0.618910 | 0.609942 | 99.500000 | 13.000000 | 8.500000 |
| test plus20 | 0.905964 | 0.740075 | 0.803128 | 0.769573 | 0.550117 | 0.597678 | 0.572365 | 0.623965 | 0.605742 | 98.700000 | 12.100000 | 8.600000 |

## 7. Threshold Tuning Results

### Baseline ROI tuning

Best:

```text
foreground_threshold: 0.6
affinity_threshold: 0.35
min_instance_size: 1500
selection_score: 0.950614
ROI P@0.5: 0.778973
ROI R@0.5: 0.645417
ROI F1@0.5: 0.700693
ROI PQ@0.5: 0.557888
ROI AJI: 0.642842
```

Full-volume effect:

- Validation precision improved: `0.760088 -> 0.765018`.
- Validation split reduced: `13.5 -> 12.8`.
- Test precision improved: `0.735582 -> 0.739376`.
- Test recall and F1@0.5 decreased.
- This is a precision-biased threshold, not a clear replacement for the baseline.

### Contact-heavy ROI tuning

Best:

```text
foreground_threshold: 0.55
affinity_threshold: 0.4
min_instance_size: 1500
selection_score: 0.948876
ROI P@0.5: 0.772905
ROI R@0.5: 0.645930
ROI F1@0.5: 0.698532
ROI PQ@0.5: 0.558647
ROI AJI: 0.643527
```

Notes:

- `min_instance_size=1500` stayed best.
- Larger `min_instance_size` increased precision but killed recall.
- Fine-tuned threshold chosen for full-volume eval: `fg=0.55`, `affinity=0.4`, `min_size=1500`.

## 8. Observed Problems

### 8.1 Split / over-segmentation is dominant

Visual inspection of `comparison.png` and metrics both show the main failure mode is split:

- predicted instance colors change too often along the same neuron
- `instance_pred_count` is usually greater than `instance_true_count`
- split count is consistently higher than merge count

Representative difficult cases:

```text
output_val_N150_K90_R95_s2026062504
output_test_N150_K82_R91_s2026063502
output_test_N150_K87_R93_s2026063507
```

Example: `output_test_N150_K82_R91_s2026063502`

- ft20: pred `110` vs true `91`, precision `0.673`, F1@0.5 `0.736`
- plus20: pred `110` vs true `91`, precision `0.673`, F1@0.5 `0.736`

This difficult split-heavy case did not improve with plus20.

### 8.2 Precision/recall tradeoff

Tuning threshold and contact-heavy fine-tuning can reduce predicted instance count and improve precision, but often lowers recall.

Example on test:

- baseline F1@0.5: `0.778001`
- plus20 F1@0.5: `0.769573`
- baseline recall@0.5: `0.827457`
- plus20 recall@0.5: `0.803128`
- baseline precision@0.5: `0.735582`
- plus20 precision@0.5: `0.740075`

### 8.3 High-IoU metric improves more than F1@0.5

plus20 improves high-IoU matching:

- test F1@0.75: `0.562833 -> 0.572365`

This suggests some matched instances are cleaner, but object-level coverage/recall still suffers.

### 8.4 AJI worsened in fine-tune runs

Test AJI:

- baseline: `0.639180`
- ft20: `0.609942`
- plus20: `0.605742`

AJI worsening means the overall instance mask partition/coverage is not better, even when PQ or high-IoU F1 improves.

### 8.5 Continuing training alone is not enough

plus20 improved ft20, but did not solve the key split-heavy failures. This indicates the issue is not simply undertraining.

## 9. 已嘗試的解法

### 9.1 Full-volume baseline evaluation

Established baseline on 100 synthetic brains with train/val/test split.

Outcome:

- baseline is strong enough for a first professor report
- test F1@0.5 around `0.778`
- voxel F1 around `0.900`

### 9.2 Threshold tuning

Tried broader threshold grid:

- foreground thresholds: `0.55, 0.6, 0.65, 0.7`
- affinity thresholds: `0.15, 0.2, 0.25, 0.3, 0.35, 0.4`
- min sizes: `1500, 3000, 5000, 8000`

Outcome:

- `affinity=0.35` improved precision slightly.
- Larger min size was too aggressive and reduced recall substantially.
- Threshold tuning alone cannot solve split-heavy cases.

### 9.3 Contact-heavy sampling and loss weighting

Changed:

- `contact_probability`: `0.30 -> 0.45`
- `foreground_probability`: `0.55 -> 0.45`
- `train_samples_per_epoch`: `1600 -> 2400`
- `affinity_negative_weight`: `2.0 -> 1.5`
- `affinity_bce_weight`: `1.0 -> 1.2`
- `affinity_dice_weight`: `0.5 -> 1.0`
- learning rate lowered to `0.0001`
- initialized from baseline best checkpoint

Outcome:

- validation precision/high-IoU improved
- test F1@0.5 worsened for ft20
- plus20 recovered part of the loss and improved split count, but still did not beat baseline F1@0.5/AJI

### 9.4 Added init checkpoint support

Changed `scripts/train.py`:

- added `--init-checkpoint`
- disallow using `resume` and `init_checkpoint` together
- `init_checkpoint` loads only model weights

Commit:

```text
10654fc Add contact-heavy fine-tuning workflow
```

## 10. Current Best Interpretation

### Baseline remains best for general F1@0.5 / AJI

On test:

```text
baseline F1@0.5: 0.778001
baseline AJI:    0.639180
```

### Plus20 is best for precision/PQ/high-IoU/split count

On test:

```text
plus20 precision@0.5: 0.740075
plus20 F1@0.75:      0.572365
plus20 PQ@0.5:       0.623965
plus20 split count:  12.1
```

Compared with baseline:

```text
precision@0.5: 0.735582 -> 0.740075
F1@0.75:       0.562833 -> 0.572365
PQ@0.5:        0.623303 -> 0.623965
split count:   13.4 -> 12.1
```

Tradeoff:

```text
recall@0.5: 0.827457 -> 0.803128
F1@0.5:     0.778001 -> 0.769573
AJI:        0.639180 -> 0.605742
merge:      7.5 -> 8.6
```

Recommended wording for professor:

```text
多 fine-tune 20 epoch 後，contact-heavy 版本比前一版穩定，
precision、PQ、高 IoU matching 和 split count 有改善。
但相對原始 baseline，F1@0.5 和 AJI 仍沒有超過 baseline，
表示目前主要瓶頸仍是接觸區域 instance 分離，而不是單純訓練不足。
```

## 11. 下一步建議

### 11.1 Add explicit boundary/contact supervision

Current affinity-only setup may not give enough direct pressure at contact boundaries.

Suggested options:

- add boundary/contact voxel target as an extra output head
- give contact boundary voxels higher loss weight
- derive boundary labels from instance labels by local neighbor disagreement

Goal:

- reduce split/merge ambiguity at touching neurites
- improve hard cases such as `output_test_N150_K82_R91_s2026063502`

### 11.2 Tune postprocessing around plus20

plus20 was evaluated with fixed threshold from ft20 ROI tuning:

```text
fg=0.55
affinity=0.4
min_size=1500
```

Next command should run threshold tuning specifically for plus20:

```bash
/usr/bin/time -v /home/usr1201/miniconda3/envs/neuron-seg/bin/python -u scripts/tune_postprocessing.py \
  --config runs/100brain_contact_finetune_plus20/config.yaml \
  --checkpoint runs/100brain_contact_finetune_plus20/best.pt \
  --all-cases \
  --foreground-thresholds 0.5,0.55,0.6,0.65 \
  --affinity-thresholds 0.3,0.35,0.4,0.45,0.5 \
  --min-instance-sizes 1000,1500,2000,3000 \
  --output-dir reports/100brain-contact-finetune-plus20-val-roi-tuning
```

Then rerun full-volume val/test only for the best threshold.

### 11.3 Case-level error report

Create a report ranking cases by:

- low precision
- high split count
- high merge count
- low AJI

Compare baseline vs plus20 case-by-case. This will show whether plus20 helps a subset of cases or just shifts the tradeoff.

### 11.4 Try a less aggressive contact fine-tune

Current contact-heavy setup may lower recall and AJI.

Try a middle setting:

```yaml
contact_probability: 0.38
foreground_probability: 0.50
affinity_negative_weight: 1.7
affinity_bce_weight: 1.1
affinity_dice_weight: 0.8
learning_rate: 0.00005
```

Goal:

- preserve baseline recall/AJI
- keep plus20 precision/high-IoU gains

### 11.5 Do not rely only on patch-level validation

Patch-level `val_loss` and foreground/affinity F1 improved from ft20 to plus20, but full-volume instance metrics showed mixed results.

Use full-volume instance metrics as the final decision criterion.

## 12. Current Files To Keep

Training outputs:

```text
runs/100brain
runs/100brain_contact_finetune
runs/100brain_contact_finetune_plus20
```

Reports:

```text
reports/100brain-full-val
reports/100brain-full-test
reports/100brain-full-val-aff035
reports/100brain-full-test-aff035
reports/100brain-contact-finetune-val-roi-tuning
reports/100brain-contact-finetune-full-val
reports/100brain-contact-finetune-full-test
reports/100brain-contact-finetune-plus20-full-val
reports/100brain-contact-finetune-plus20-full-test
```

Code/config commit:

```text
10654fc Add contact-heavy fine-tuning workflow
```

## 13. Boundary/Contact Supervision 版本（已實作）

實作 §11.1 提出的方向，作為對 split-dominant 失敗模式的主要對策。分支
`feature/boundary-contact-supervision`。

### 13.1 設計

三個互相配合的機制，全部由 `labels` 即時推導，不需重建 cache：

1. **第 5 個輸出 head：contact-boundary**。target = 前景且 6-鄰接到另一顆 neuron 的 voxel
   （`make_contact_targets` 由鄰居 label 不一致推導）。multi-task 訊號強化接觸面特徵。
2. **contact-edge 加權 affinity loss**（`affinity_contact_weight`）。對跨不同 instance 的
   affinity 邊（目標=0 的關鍵邊）加權，直接施壓在接觸面切開、內部不要切。
3. **boundary-gated agglomeration**（推論）。邊只有在 `affinity < affinity_threshold` 且
   `max(boundary 兩端) >= boundary_threshold` 時才切。neuron 內部無 boundary → 不切 →
   壓低 split；真實接觸面 boundary 高 → 仍切 → 不犧牲 merge。`boundary_threshold` 為旋鈕。

向後相容：以 `model.predict_boundary` 與 `config.get(...)` 預設值閘控，4-channel 舊
config/checkpoint 不受影響。

### 13.2 改動檔案

```text
src/neuron_seg/model.py        predict_boundary -> 5 channel head, self.out_channels
src/neuron_seg/losses.py       make_contact_targets, contact 加權, boundary BCE+Dice, LossResult
src/neuron_seg/metrics.py      affinity slice 1:4, optional boundary_counts
src/neuron_seg/inference.py    動態 channel 數, affinities_to_instances boundary gating
scripts/train.py               boundary loss/metrics 記錄, init_checkpoint 形狀相容部分載入
scripts/evaluate.py            --boundary-gating/--boundary-threshold, affinity slice 1:4
scripts/tune_postprocessing.py --boundary-thresholds grid, --boundary-gating
scripts/plot_training.py       boundary F1 panel
configs/100brain_boundary.yaml          正式設定（60 epoch, predict_boundary）
configs/100brain_boundary_smoke.yaml    smoke 設定
scripts/run_boundary_experiment.sh      端到端腳本
tests/test_pipeline.py                  4 個新測試（共 10 passed）
```

### 13.3 設定要點（`configs/100brain_boundary.yaml`）

```yaml
model:
  predict_boundary: true
loss:
  affinity_contact_weight: 3.0
  boundary_pos_weight: 8.0
  boundary_bce_weight: 1.0
  boundary_dice_weight: 1.0
data:
  contact_probability: 0.40   # 比 0.45 溫和, 保 recall
  foreground_probability: 0.45
inference:
  boundary_threshold: 0.5
  use_boundary_gating: true
```

從頭訓練 60 epoch（與 baseline 同條件好比較）。亦可加
`init_checkpoint: runs/100brain/best.pt` 暖啟動 backbone（head 重新初始化，已驗證
load 64 / skip head.weight,head.bias）。

### 13.4 已驗證

```text
pytest: 10 passed
smoke 訓練 (1 epoch, base_channels=8): history.csv 含 boundary_* 欄位, 正常收斂
tune_postprocessing --boundary-gating on: boundary_threshold 進入 grid, best_thresholds.json 正常
evaluate --boundary-gating on/off: 正常切換, metrics 記錄 boundary_gating/boundary_threshold
4-channel baseline 仍可評估 (向後相容)
```

### 13.5 執行

```bash
bash scripts/run_boundary_experiment.sh
```

### 13.6 下一步判讀

- 以 §6 的 full-volume instance metrics（特別是 F1@0.5、AJI、split count）為最終判準。
- 比較 gating on vs off ablation，確認 split count 是否確實下降而 merge 不爆。
- 若 boundary head F1 偏低，先調 `boundary_pos_weight`；若 over-merge，提高 `boundary_threshold`。

## 14. 第一次 boundary run 結果 + balanced loss 修正

### 14.1 第一次 run（`100brain_boundary`, 60 epoch, 從頭）診斷

| 指標 (test) | baseline | boundary GATE-ON | boundary GATE-OFF |
|---|---:|---:|---:|
| F1@0.5 | 0.778 | 0.720 | 0.719 |
| AJI | 0.639 | 0.534 | 0.593 |
| voxel_f1 | 0.900 | 0.912 | 0.909 |
| split | 13.4 | 12.3 | 14.4 |
| merge | 7.5 | 9.6 | 8.4 |
| pred_count (true 90.8) | 102.3 | 99.7 | 110.6 |

gating 的乾淨對照（同模型同閾值, test）：pred 110.6→99.7、split 14.4→12.3、
precision 0.657→0.690（皆改善），但 recall 0.796→0.755、merge 8.4→9.6、AJI 0.593→0.534
（皆變差）。F1@0.5 幾乎不變。

**根因：boundary head 完全沒學起來。** `val_boundary_f1 = 0.0000` 在全部 60 epoch
（含 train）都是 0。

```text
epoch  val_bnd_f1  val_bnd_bce  val_bnd_dice
   1     0.0000      0.0011       0.9999
  60     0.0000      0.0029       0.6226
```

- contact voxel 極稀疏（~0.1% 量級）。`F.binary_cross_entropy_with_logits` 對全體 voxel
  取平均，海量負樣本把 loss 稀釋到 ~0.001，`boundary_pos_weight=8` 完全不夠 →
  head 學會「整片輸出接近 0」，BCE 幾乎無梯度。只有 Dice 給梯度（1.0→0.62），但機率
  從未越過 0.5 → f1@0.5 恆為 0。
- 旁證：val-ROI tuning top-8 在 boundary_threshold 0.3~0.7 指標完全相同（boundary 機率
  幾乎全 <0.3，gate 在 ROI 無作用）。selection_score 在各 knob 上平坦 → tuner 退回最寬鬆
  的 `fg=0.45/aff=0.3/min=1000`，轉移到全腦變碎 → AJI 崩。模型 patch-level
  `val_fg_f1=0.9239`、`val_aff_f1=0.9194` ≈ baseline，**backbone 沒壞，退步全來自後處理**。

### 14.2 修正：density-balanced boundary BCE

`src/neuron_seg/losses.py` 新增 `balanced_bce`：分別取**正樣本平均**與**負樣本平均**再加權
合併 `(pos_weight*mean_pos + mean_neg)/(pos_weight+1)`。每個 class 各自平均 →
對前景/背景密度不變，極稀疏正樣本不會被稀釋。

```text
boundary_pos_weight 語意改變：原本是 raw BCE pos_weight，現在是
balanced BCE 的正/負 class 強調比，預設 3.0。
```

驗證（1-epoch smoke, base_channels=8）：

```text
修正前: train_boundary_bce_loss ~0.001, val_boundary_f1=0 (60 epoch 都 0)
修正後: train_boundary_bce_loss 0.3704, val_boundary_bce_loss 0.2371,
        val_boundary_f1 0.0006 (>0), val_boundary_recall 1.0  # 1 epoch 就活了
pytest: 11 passed（新增 density-invariance 回歸測試）
```

### 14.3 其他改動

- `configs/100brain_boundary.yaml`: `boundary_pos_weight 8.0 -> 3.0` + 註解新語意。
- `scripts/tune_postprocessing.py`: 新增 `--aji-weight`（預設 0.25 維持舊行為），
  讓 threshold 選擇可加重 AJI、避免選到碎片化的點。
- `scripts/run_boundary_experiment.sh`: 重跑前先把舊 `runs/`、`reports/` 封存成
  `*-archive-<時間戳>`；tuning grid `min_instance_size` 下限提到 1500、`--aji-weight 0.5`。

### 14.4 重新訓練

```bash
bash scripts/run_boundary_experiment.sh
```

判讀重點：先確認 `runs/100brain_boundary/history.csv` 的 `val_boundary_f1` 明顯 >0
（例如 >0.3）再看 full-volume；boundary head 有效後，gating on/off ablation 與
`boundary_threshold` tuning 才有意義。

### 14.5 對齊 baseline 以利公平比較

第一次 boundary run 的訓練預算與取樣和 baseline 不同（60×2000 vs 50×1600 ≈ 1.5×
訓練量；fg/contact 取樣 0.45/0.40 vs 0.55/0.30），贏了也會被質疑「只是訓練更久」。
重訓前把這些**對齊回 `configs/100brain.yaml`**，只保留 boundary 方法本身的差異：

| 項目 | baseline | boundary（對齊後） |
|---|---|---|
| epochs | 50 | 50 |
| train_samples_per_epoch | 1600 | 1600 |
| foreground_probability | 0.55 | 0.55 |
| contact_probability | 0.30 | 0.30 |
| base_channels / dropout | 16 / 0.1 | 16 / 0.1 |
| learning_rate / wd / batch | 3e-4 / 1e-4 / 2 | 3e-4 / 1e-4 / 2 |
| affinity / fg loss 權重 | 同 | 同 |
| **predict_boundary** | — | true |
| **affinity_contact_weight** | 1.0 | 3.0 |
| **boundary loss / gating** | — | 有 |
| seed | 42 | 44（影響可忽略） |

因此「baseline vs boundary(gate-OFF)」分離出訓練期 supervision（boundary head +
contact 加權）的效果，「gate-OFF vs gate-ON」再分離出推論期 gating 的效果，三者各自可歸因。
每個模型都用自己在 val 選出的最佳閾值評 test（標準做法）。

## 15. boundary_pos_weight=3 過度預測 → 調為 1.0

對齊後的第一次重訓（`boundary_pos_weight=3`）跑到 15~16 epoch 時觀察到：

| 部分 | 狀態 |
|---|---|
| backbone | 健康：val_loss 1.72→1.53、fg_f1 0.888→0.915、aff_f1 0.870→0.914（貼 baseline ~0.92） |
| boundary recall | 釘在 ~0.99–1.0 |
| boundary precision | 死平在 ~0.0002（15 epoch 零移動） |
| boundary dice loss | 死平在 ~0.999（輸出近乎均勻，完全沒定位） |
| boundary f1 | ~0.0005 |

**診斷**：失敗模式從上一版的「全預測負」翻成「全預測正」。平衡 BCE 在 pos_weight=3 下，
正樣本項佔 loss 的 3/4，模型靠「到處猜正」就能壓低 BCE（recall 拉滿），不需要定位 →
Dice 拿不到梯度。這是該 pos_weight 的 loss 最佳解，多跑 epoch 不會好。

佐證：affinity head 已達 f1 0.91（每個 voxel 判斷鄰居是否同 instance，接觸面 = affinity 0），
**接觸定位的特徵早已存在**，boundary head 幾乎是其簡單函數，純粹被 pos_weight=3 壓垮。

**修正**：`boundary_pos_weight 3.0 -> 1.0`（只動這一個權重）。

- pos_weight=1 時正樣本仍佔 BCE 50%（相對 ~2% 自然頻率 = ~25× 加權），訊號足夠且不過度。
- 兩個極端（全正 / 全負）在平衡 loss 下被等量懲罰 → 逼模型真正定位。
- 略偏精準，正合 gating 需求（neuron 內部要正確判定「無 boundary」才不會亂切）。
- 操作點由 inference 的 `boundary_threshold` 掃描決定，不靠 loss 硬調。

其餘權重不動（backbone/affinity 已驗證健康，且需與 baseline 可比）。判讀：重訓 ~15 分鐘後
先看 `val_boundary_precision` 是否離開 0.0002 地板、`val_boundary_dice_loss` 是否開始下降
（= 真的在定位），再決定是否需要進一步（例如把 boundary target 膨脹 1 voxel 讓薄接觸面更好學）。

## 16. pos_weight=1 仍不足 → 膨脹 boundary target（薄 sheet 問題）

`boundary_pos_weight=1` 重訓到 5 epoch 時仍退化：

| 指標 | pos_weight=1, ep0–4 |
|---|---|
| precision | 0.0003→0.0005（仍在地板） |
| recall | ~0.98（仍釘高） |
| dice loss | 0.9996→0.9993（仍平在 ~0.999） |
| f1 | ~0.0008 |

backbone 仍健康（val_loss 1.76→1.60、fg_f1 0.885→0.901、aff_f1 0.859→0.906）。

**根因（非權重）**：contact-boundary target 是 **1-voxel 厚的薄片**。affinity head 同期
0.86→0.91 學得很快，但 boundary 的 **Dice loss 平在 0.999 完全不動** → 近乎錯位的預測 overlap=0、
Dice 拿不到梯度 → head 退化成「到處猜正」。純調權重只會在「全正↔全負」之間翻面，**解決不了
薄 target 不可學的問題**。

**修正**：`make_contact_targets(labels, dilation)`，把 boundary 體素 target 用 3D max-pool
膨脹 ±1 voxel（3-voxel band）再 mask 回 foreground（`boundary_dilation: 1`）。

- 只膨脹 **boundary 體素 target**；`contact_edges`（affinity 加權用）維持精確，仍對準真正接觸面。
- 對 gating 安全：band 只在接觸面附近變厚（本來就要切的地方），neuron 內部遠離接觸處仍判定
  「無 boundary」→ split-healing 不受影響。
- `metrics.update_batch_counts` 與 `train.run_epoch` 都把 `boundary_dilation` 串進去，
  讓 boundary 指標對齊訓練 target。

驗證（1-epoch smoke, base_channels=8）：

```text
膨脹前(薄): val_boundary_precision ~0.0003
膨脹後:     val_boundary_precision 0.0021  (~7x off the floor at epoch 1)
pytest: 12 passed（新增 dilation 測試）
```

判讀：重訓 ~15 分鐘後看 `val_boundary_dice_loss` 是否明顯 <0.99 且 `val_boundary_precision`
持續上升（= head 真的在定位 3-voxel band）。若成功，gating 才終於有意義的 boundary 訊號可用。

## 17. 最終結果：gate-ON 全面勝過 baseline（dilation=1, pos_weight=1, 50 epoch）

跑完 50 epoch + tuning + full val/test + gate on/off ablation。

### 17.1 patch-level（再次「看起來」退化，但其實有用）

```text
epoch 50: fg_f1 0.9201, aff_f1 0.9157（貼 baseline）
          boundary f1@0.5 0.0089, precision 0.0045, dice_loss 0.9931
```

boundary f1@0.5 仍 ~0——**但這是誤導性指標**。balanced BCE 的常數最佳解是「prob≈0.5 到處」，
在 threshold 0.5 下會被判成「到處都正」→ recall~1、precision=base rate。然而 head 其實學到了
**相對結構**（接觸面的機率比內部高），只是對 0.5 校準很差。val ROI tuning 選到
`boundary_threshold=0.7`，正好把這個相對訊號取出來。

### 17.2 full-volume（每個模型用自己 val 選的閾值；訓練預算/取樣已對齊）

選定閾值：baseline 用自己的；boundary 用 `fg=0.45, aff=0.45, min=1500, boundary=0.7`。

TEST：

| metric | baseline | gate-OFF | gate-ON |
|---|---:|---:|---:|
| F1@0.5 | 0.778 | 0.775 | **0.783** |
| F1@0.75 | 0.563 | 0.539 | **0.566** |
| PQ@0.5 | 0.623 | 0.614 | **0.625** |
| AJI | 0.639 | 0.648 | **0.650** |
| split | 13.4 | 13.3 | **12.5** |
| merge | 7.5 | **5.9** | 6.3 |
| P@0.5 / R@0.5 | 0.736 / 0.827 | 0.725 / 0.835 | **0.738 / 0.836** |

VAL：

| metric | baseline | gate-OFF | gate-ON |
|---|---:|---:|---:|
| F1@0.5 | 0.791 | 0.804 | **0.816** |
| AJI | 0.628 | 0.654 | **0.662** |
| split | 13.5 | 14.3 | **13.0** |
| merge | 7.4 | **5.3** | 5.6 |

### 17.3 結論

- **gate-ON 在兩個 split 幾乎所有指標都最佳，且勝過 baseline**（test F1@0.5 +0.005、AJI +0.011、
  split −0.9、merge −1.2；val 差距更大 F1 +0.025、AJI +0.034）。這是目前第一個真正贏 baseline 的設定。
- 故事一致：**contact 加權 affinity** → 接觸面切得乾淨 → merge 大降（test 7.5→5.9）、AJI 升；
  **boundary gating** → 內部沒 boundary 不亂切 → split 降（13.3→12.5），且沒把 merge 的好處吐回去。
- **gate-ON vs gate-OFF 是乾淨 ablation**（同模型同閾值，只切換 gate）：gating 確實降 split、升
  F1/PQ/AJI/precision → boundary 訊號真的有被用到，即使它的 f1@0.5 很難看。
- 三次 boundary 失敗的教訓鏈：plain BCE 全 0 → balanced BCE 修活但 pos_weight=3 全 1 →
  pos_weight=1 仍卡 prob≈0.5 常數 → **dilation 讓薄 sheet 可學 + boundary_threshold=0.7 取出相對訊號** → 成功。
- 不要只看 patch-level f1；**full-volume instance metrics + gate ablation 才是最終判準**。

### 17.4 產出

```text
runs/100brain_boundary/{best.pt,history.csv,config.yaml}
reports/100brain-boundary/training.png
reports/100brain-boundary/comparison.md         # baseline vs gate-OFF vs gate-ON 表
reports/100brain-boundary/full-{val,test}/      # gate-ON，含 prediction_labels.nii.gz, comparison.png
reports/100brain-boundary/full-{val,test}-nogate/
```

### 17.5 可再優化（非必要）

- boundary head 仍可更好：3×3×3 head（鄰居 context）、或 boundary_dice_weight 加重，可能讓 gating 收益再放大。
- 對 gate-ON 單獨再做一次 threshold 微調（目前沿用 ROI 選的）。

## 18. Mutex watershed agglomeration（#1，負結果但有價值）

目標：用更好的 agglomeration 同時降 split 與 merge（不是用閾值在兩者間 trade）。在**同一個
checkpoint**（`runs/100brain_boundary/best.pt`，不重訓）上試 mutex watershed。

### 18.1 方法

`inference.mutex_watershed_instances`：foreground 先在高 affinity 門檻下 CC 成 supervoxel，
建 region-adjacency graph（attractive=mean affinity；repulsive=`affinity_repulsion*(1-mean_aff)
+ boundary_repulsion*mean_boundary`），用 mutex watershed 全域一致地切分（在 RAG 上跑，數千節點，
純 Python 也快；affogato/elf 未安裝故自行實作）。CLI：`--agglomeration mutex` 等。

### 18.2 結果（test，各自 val 選參數）

| metric | gate-ON | mutex v1 | mutex v2(低 repulsion) |
|---|---:|---:|---:|
| F1@0.5 | **0.783** | 0.760 | 0.766 |
| F1@0.75 | **0.566** | 0.518 | 0.538 |
| AJI | 0.650 | 0.655 | 0.652 |
| split | **12.5** | 14.2 | 14.0 |
| merge | 6.3 | **5.1** | 5.5 |
| split+merge | **18.8** | 19.3 | 19.5 |

v1 tuner 選 `affinity_repulsion=1.0`（grid 下界）、`boundary_repulsion=0`；v2 擴大下探選
`aff_rep=0.5, bnd_rep=0.25`。兩版皆**降 merge 但增 split，總錯誤量比 gate-ON 高**。

### 18.3 結論與診斷

- **mutex 沒贏 gate-ON。** 它只是把 split↔merge 沿 tradeoff 曲線往「少 merge」移動，沒有同時降低。
- 關鍵：mutex 要「同時降兩者」需要**乾淨的 repulsion 訊號**。我們的 repulsion 只有
  `(1-affinity)`（在薄處過度切→更多 split）和 boundary head（太未校準，tuner 幾乎不用它，
  bnd_rep≈0–0.25）。
- 對照 gate-ON：boundary head 當「**可合併許可**」（low boundary→connect，對其 ~0.5 校準魯棒）有用；
  當 mutex 的「**強制切開**」訊號則太雜。同一顆 head，一個方向有用、一個方向沒用。
- 文獻上 mutex watershed 能同時降 split/merge，靠的是**乾淨的 long-range affinity** 當 repulsion。
  我們沒有 → mutex 發揮不出來。**這正是 #2（long-range affinities）的證據。**

### 18.4 判定

- **production 設定維持 gate-ON**（目前最佳）。
- 瓶頸是**證據（short-range affinity + 弱 boundary）**，不是 agglomeration 演算法。
- 下一步建議 **#2：long-range affinities**（多 offset 預測 +z/+y/+x 與 +3/+9…），可同時：
  (a) 提供 mutex 需要的乾淨 repulsive 長程邊；(b) 用冗餘短長程證據橋接薄纖維斷點（降 split）。
  屆時 mutex watershed 應能真正同時降 split 與 merge。

產出：`reports/100brain-boundary-mutex{,2}/`；程式：`72b0652`。

## 19. Long-range affinities（#2）：LR gate-ON 成為新最佳

模型改為預測 short-range（+1）與 long-range（+3, +9）affinity，共 9 個 affinity channel
+ foreground + boundary = 11 channel（`configs/100brain_longrange.yaml`，`affinity_offsets`
可設定）。訓練預算與 baseline 對齊。同一顆模型用**兩種 agglomeration** 評估。

### 19.1 訓練（健康）

```text
50 epoch: fg_f1 0.9165, aff_f1(9ch) 0.8888（含較難的 +3/+9），boundary f1@0.5 ~0.009
aff_f1 從 0.78 一路升到 0.89 → long-range channel 確實可學。
model params 2.80M（比 5-channel 只多 ~100，head 增 6 output channel）。
```

### 19.2 Full-volume（test，各自 val 選設定）

| metric | baseline | gate-ON(前最佳) | **LR gate-ON** | LR mutex |
|---|---:|---:|---:|---:|
| F1@0.5 | 0.778 | 0.783 | **0.793** | 0.770 |
| F1@0.75 | 0.563 | 0.566 | **0.589** | 0.550 |
| PQ@0.5 | 0.623 | 0.625 | **0.634** | 0.611 |
| AJI | 0.639 | 0.650 | **0.662** | 0.655 |
| P@0.5 | 0.736 | 0.738 | **0.747** | 0.712 |
| R@0.5 | 0.827 | 0.836 | **0.846** | 0.841 |
| split | 13.4 | 12.5 | **12.2** | 14.2 |
| merge | 7.5 | 6.3 | 6.1 | **5.7** |
| split+merge | 20.9 | 18.8 | **18.3** | 19.9 |

### 19.3 結論（正面，但機制與預期不同）

- **LR gate-ON 是新最佳**：test 幾乎每個指標最好，且**同時**降 split（13.4→12.2）與 merge
  （7.5→6.1）vs baseline、也小勝前最佳（F1@0.5 +0.010、F1@0.75 +0.023、AJI +0.012、
  split+merge 18.8→18.3）。這達成了「同時降 split 與 merge」的目標。
- **關鍵洞察**：贏的來源**不是 mutex**，而是 **long-range affinity 當 auxiliary task 改善了
  共用 backbone**。gate-ON 只用 short-range + boundary，卻因為多任務訓練讓 short-range/foreground/
  boundary 預測都變好（F1@0.75 +0.023 尤其明顯 = instance 邊界更乾淨）。
- **LR mutex 仍沒贏 gate-ON**：還是把 split 換成 merge（split 14.2、merge 5.7 最低）。
  診斷：本資料是**稀疏的細神經**，offset 9 常常跨出神經到背景/別的神經 → long-range affinity
  當 repulsion 訊號偏雜 → mutex 過度切。long-range affinity 在**密集 EM**（空間填滿）才是乾淨的
  repulsion；在稀疏 FlyCircuit 神經上主要價值是**多任務正則化**，不是直接的 mutex repulsion。
  tuner 選 long_range_repulsion=0.5（偏低）也印證訊號偏雜。

### 19.4 判定

- **新 production 設定：LR gate-ON**（`runs/100brain_longrange/best.pt` +
  `--agglomeration connected --boundary-gating on --foreground-threshold 0.45
  --affinity-threshold 0.45 --min-instance-size 1500 --boundary-threshold 0.7`）。
- 若特別想壓 merge，可用 LR mutex（merge 最低 5.7），但代價是 split 上升、F1 下降。
- 產出：`reports/100brain-longrange/`（comparison.md、training.png、mutex/gate full val/test）。
  程式：`407d91e`。

### 19.5 可再優化

- 三個模型都是各自 val 選閾值；可對 LR gate-ON 再細調 boundary_threshold。
- long-range 對稀疏神經雜 → 可改用較短的 long offset（如 +3, +5）而非 +9；或只把 long-range
  當 auxiliary loss、推論完全走 gate-ON。
- boundary head 3×3×3 / dice 加重仍是獨立可試項。

## 20. Offset sweep：較短 long offset 沒有比較好，+9 仍最佳

依 §19.5，測試較短的 long offset（單 GPU 依序跑）：

- `lr135`：+1, +3, +5（max 5）
- `lr123`：+1, +2, +3（max 3，密集短程 control）

vs 現有 `+1, +3, +9`（=100brain-longrange）。全部 9 channel、預算對齊。

### 20.1 TEST（各自 gate-ON，各自 val 選閾值）

| metric | baseline | +9(最佳) | lr135(+5) | lr123(+2,+3) |
|---|---:|---:|---:|---:|
| F1@0.5 | 0.778 | **0.793** | 0.777 | 0.782 |
| F1@0.75 | 0.563 | **0.589** | 0.580 | 0.582 |
| AJI | 0.639 | **0.662** | 0.640 | 0.639 |
| R@0.5 | 0.827 | **0.846** | 0.821 | 0.825 |
| split | 13.4 | 12.2 | **11.1** | 11.6 |
| merge | 7.5 | 6.1 | 7.1 | 7.2 |

### 20.2 關鍵發現：affinity-F1 與下游成反比

| model | aff-F1（越短越好學） | F1@0.5（下游） |
|---|---:|---:|
| +9 | 0.889（最難） | **0.793（最佳）** |
| +5 | 0.892 | 0.777 |
| +2,+3 | 0.901（最易） | 0.782 |

**最難預測的 offset（+9）給出最好的 instance segmentation。** 較短 offset 好學（aff-F1 高）但
instance 較差。所以增益不是「更多/更乾淨的 affinity 監督」，而是**真正的長程訊號**教會 backbone
短 offset 學不到的東西。lr123（無真長程、只密集短程）證實：最好學、卻無增益。**寬範圍 / 真長程才是重點。**

### 20.3 副產物

- `lr135 mutex` 的 merge 降到 **3.3**（比 +9-mutex 5.7、baseline 7.5 都低很多）→ 較短 offset
  確實給更乾淨的 repulsion（印證 §19 診斷），但過度切（split 16.3）→ 非淨勝。若下游特別怕 merge，
  這是最低 merge 的選項。

### 20.4 判定

- **production 維持 `+1/+3/+9` 的 LR gate-ON**（§19.4）。offset sweep 確認它是 sweet spot，
  排除較短的替代方案。
- 更寬（如 +27）預期在稀疏細神經上幾乎必定跨出神經 → 訊號偏雜，低期望值；不建議。
- 進一步提升的高價值方向已非 offset，而是：boundary head 3×3×3（gate-ON 依賴 boundary）、
  或用充足算力把 +9 模型訓更久/更大。
- 產出：`reports/100brain-lr135/`、`reports/100brain-lr123/`；程式 `c239f6b`。

## 21. Boundary head 3×3×3 context head：null 結果

給 contact-boundary channel 專屬的 3×3×3 context head（Conv3d→GroupNorm→SiLU→Conv1×1），
fg/affinity 維持 1×1（`boundary_head_kernel: 3`，向後相容）。基於最佳的 +1/+3/+9 設定。

### 21.1 TEST

| metric | baseline | +9 gate(最佳) | bhead3 gate | bhead3 mutex |
|---|---:|---:|---:|---:|
| F1@0.5 | 0.778 | **0.793** | 0.780 | 0.772 |
| F1@0.75 | 0.563 | **0.589** | 0.565 | 0.535 |
| AJI | 0.639 | **0.662** | 0.636 | 0.637 |
| merge | 7.5 | **6.1** | 7.1 | 6.9 |
| split+merge | 20.9 | **18.3** | 19.3 | 20.0 |

### 21.2 結論

- **3×3×3 boundary head 沒幫助**：bhead3 gate-ON（0.780）與 +9 gate-ON（0.793）相當甚至略低；
  boundary dice 全程 ~0.994（與 1×1 相同，無定位改善）。early check（epoch 4）就看到
  boundary precision/f1/dice 與 1×1 幾乎完全一樣，最終確認。
- **診斷**：U-Net decoder 已給最後一層很大的 receptive field，末端再加 3×3×3 是冗餘 →
  head 的 receptive field 不是瓶頸。boundary 的極限是**本質難度**（稀疏薄接觸面），不是 head 容量。
- 產出：`reports/100brain-bhead3/`；程式 `18b699c`。

## 22. 目前總結與定案

探索鏈（全部有 commit + 測試 + 各節記錄）：

```
balanced BCE 救活 boundary head → dilation 讓薄 sheet 可學 → gate-ON 首度贏 baseline
→ mutex(#1) 負結果、指向長程 → long-range(#2) +9 gate-ON 成為最佳（auxiliary-task 效應）
→ offset sweep：+9 是 sweet spot，較短沒幫助 → 3×3×3 boundary head：null
```

**定案 production 設定 = +1/+3/+9 LR gate-ON**（`runs/100brain_longrange/best.pt`）：

```bash
python scripts/evaluate.py \
  --config runs/100brain_longrange/config.yaml \
  --checkpoint runs/100brain_longrange/best.pt \
  --split test --all-cases --full-volume \
  --agglomeration connected --boundary-gating on \
  --foreground-threshold 0.45 --affinity-threshold 0.45 \
  --min-instance-size 1500 --boundary-threshold 0.7
```

vs baseline（test）：F1@0.5 0.778→**0.793**、F1@0.75 0.563→**0.589**、AJI 0.639→**0.662**、
split 13.4→**12.2**、merge 7.5→**6.1**（split 與 merge 同時下降）。

架構/演算法層面的點子已收斂到 diminishing returns。剩餘唯一有機會再進步的是**純放大**
（+9 模型訓更久 / base_channels 加大），非新想法。

## 23. Scale-up：base_channels 32 → 新最佳（尤其 F1@0.75）

放大最佳 +9 設定：`base_channels 16→32`（11.2M params, 4×）、`epochs 50→100`、
`samples 1600→2400`（`configs/100brain_scale32.yaml`）。11.5h 訓練、fits 5.5GB。

### 23.1 模型 fit 明顯變好

```text
base=16: aff9 0.8888, val_loss 1.4654
base=32: aff9 0.9013, val_loss 1.3000（epoch ~90 收斂，之後平）
```

### 23.2 TEST（scale32 重新調 threshold：affinity 0.4→0.5 修 merge）

| metric | baseline | +9 base16 | scale32 |
|---|---:|---:|---:|
| F1@0.5 | 0.778 | 0.793 | **0.796** |
| F1@0.75 | 0.563 | 0.589 | **0.619** |
| PQ@0.5 | 0.623 | 0.634 | **0.648** |
| AJI | 0.639 | **0.662** | 0.654 |
| split | 13.4 | 12.2 | 11.6 |
| merge | 7.5 | **6.1** | 7.5 |

VAL 更明顯：scale32 F1@0.5 0.838（+9 0.815）、F1@0.75 0.624（0.578, **+0.046**）、
AJI 0.676（0.649）、split 10.9 全面勝。

### 23.3 結論

- **scale-up 有效，scale32 成為新最佳**：F1@0.5、F1@0.75、PQ、precision 兩個 split 皆最佳；
  最大亮點 **F1@0.75（乾淨的高 IoU instance）** test +0.030 / val +0.046 —— 正是增加容量該買到的。
- 唯一 +9 base16 略勝處：merge 較低（6.1 vs 7.5）→ test AJI 略高（0.662 vs 0.654）。
- **重要教訓**：越大的模型 affinity 越 sharp，需要**更高的 affinity_threshold**（0.4→0.5）才不會過度
  連接（merge）。已把 `run_longrange_experiment.sh` 的 gate 調參 grid 放寬到 0.4–0.55。
- base=32 在 epoch ~90 收斂（val_loss 平）→ 續訓無益；下一個容量槓桿是 base=48 或 128³ patch。
- **production 更新為 scale32 retuned**：`runs/100brain_scale32/best.pt` +
  `--agglomeration connected --boundary-gating on --foreground-threshold 0.45
  --affinity-threshold 0.5 --min-instance-size 1500 --boundary-threshold 0.7`。
- 產出：`reports/100brain-scale32{,-retune}/`；程式 `83459a1`。

## 24. Scale-up base=48：新最佳且修好 base=32 的 merge/AJI

再放大：`base_channels 48`（25.2M params），其餘同 scale32。gate tuner 選
`affinity_threshold=0.55`（更高，放寬後的 grid 抓到）。

### 24.1 TEST — 完整 scale-up ladder

| metric | baseline | base16 | base32 | base48 |
|---|---:|---:|---:|---:|
| F1@0.5 | 0.778 | 0.793 | 0.796 | **0.798** |
| F1@0.75 | 0.563 | 0.589 | 0.619 | **0.625** |
| PQ@0.5 | 0.623 | 0.634 | 0.648 | **0.653** |
| AJI | 0.639 | 0.662 | 0.654 | **0.664** |
| split | 13.4 | 12.2 | 11.6 | 11.6 |
| merge | 7.5 | 6.1 | 7.5 | 6.6 |

VAL：base48 F1@0.5 0.841 / F1@0.75 0.636 / AJI 0.680 / split 10.1 / merge 5.9，全面最佳。

### 24.2 結論與定案

- **base48 是新最佳**，且修好了 base32 的 merge/AJI 退步（merge 7.5→6.6、AJI 0.654→**0.664**，
  重新超過 base16 的 0.662），同時保留 F1@0.75 的乾淨度增益。
- 增量遞減很明顯：F1@0.75 增量 16→32 **+0.030**、32→48 **+0.006**；F1@0.5 32→48 **+0.002**（≈噪音）。
  主要實質增益是 AJI/merge 的重新平衡。
- **base64 不建議**：~70M params、~30h、預期增益已進入噪音級 → 低價值。
- **最終定案 production = base48 gate-ON**（`runs/100brain_scale48/best.pt`）：

```bash
python scripts/evaluate.py \
  --config runs/100brain_scale48/config.yaml \
  --checkpoint runs/100brain_scale48/best.pt \
  --split test --all-cases --full-volume \
  --agglomeration connected --boundary-gating on \
  --foreground-threshold 0.45 --affinity-threshold 0.55 \
  --min-instance-size 1500 --boundary-threshold 0.7
```

### 24.3 vs baseline（最終戰績，test）

| | baseline | **base48** | Δ |
|---|---:|---:|---:|
| F1@0.5 | 0.778 | 0.798 | +0.020 |
| F1@0.75 | 0.563 | 0.625 | **+0.062** |
| PQ@0.5 | 0.623 | 0.653 | +0.030 |
| AJI | 0.639 | 0.664 | +0.025 |
| split | 13.4 | 11.6 | −1.8 |
| merge | 7.5 | 6.6 | −0.9 |

split 與 merge 同時下降，所有品質指標上升；高 IoU（F1@0.75）進步最大 +0.062。
產出：`reports/100brain-scale48/`（含 comparison.md）；程式 `9a7ee5a`。

