# Synthetic FlyCircuit Neuron Instance Segmentation

這個 repository 提供一個可執行的 3D instance segmentation baseline，用於
`leakage_safe_1_20000/` 中有 100 顆由 SynthesizeBrain
產生的 identity-safe 合成腦：80 train、10 validation、10 test。

## 問題定義

- 輸入：`intensity.nii.gz`，單通道 3D intensity volume。
- Ground truth：`labels.nii.gz`，背景為 0，每個 neuron 有獨立 label ID。
- neuron 可以接觸，但不存在 voxel overlap。
- 目標：由 intensity 預測每個 neuron 的 3D instance mask。

資料中的前景只占不到 1% voxel，因此單看 accuracy 會嚴重高估模型。流程同時報告
voxel-level precision、recall、F1/Dice、IoU，以及 instance-level IoU matching、
PQ、AJI、split 和 merge errors。

## 方法

模型是 patch-based 3D residual U-Net，輸出 4 個 channels：

1. neuron foreground probability。
2. voxel 與 `+z` 鄰居屬於同一 instance 的 affinity。
3. voxel 與 `+y` 鄰居屬於同一 instance 的 affinity。
4. voxel 與 `+x` 鄰居屬於同一 instance 的 affinity。

推論後將高 affinity 的 foreground voxels 建成 graph，透過 connected components
還原 neuron instances。Affinity supervision 可以直接學習在接觸面切開不同 neuron，
比單純 semantic segmentation 後再做 connected components 更符合此資料特性。

### Contact-boundary supervision（可選）

針對主要錯誤是 **split / over-segmentation**、瓶頸在接觸面的問題，提供一個強化版模型
（`model.predict_boundary: true`），在 affinity 之外多三個機制：

1. **第 5 個輸出 head：contact-boundary**。監督「前景且 6-鄰接到另一顆 neuron」的接觸面
   voxel（由 instance label 鄰居不一致即時推導，不需重建 cache）。這個 multi-task 訊號
   逼共用 encoder 在接觸面學出更乾淨的特徵。
2. **contact-edge 加權 affinity loss**（`loss.affinity_contact_weight`）。對「跨不同 neuron
   的接觸邊」（affinity 目標=0 的關鍵邊）加權，加大「該切的切、不該切的不要切」的壓力。
3. **boundary-gated agglomeration**（推論，`inference.use_boundary_gating: true`）。一條邊只有在
   `affinity 低` **且** `該處 boundary 機率 ≥ boundary_threshold` 時才切開；neuron 內部沒有
   boundary，即使 affinity 偶爾下掉也不切 → 直接壓低 split，真實接觸面仍會切 → 不犧牲 merge。
   `boundary_threshold` 即此 precision/recall 旋鈕，可用 `tune_postprocessing.py` 掃描。

此版本完全向後相容：4-channel 的舊 config / checkpoint 照常運作。`train.py --init-checkpoint`
會做形狀相容的部分載入，可用 baseline best checkpoint 暖啟動 backbone（只有新的 head 重新初始化）。

資料切分由 SynthesizeBrain 在**原始 FlyCircuit neuron identity** 層級完成：

- 同一原始 neuron 的所有衍生 volume 只能屬於 train、validation、test 其中之一。
- 每個 synthetic brain 的 `run_metadata.json` 與 `neuron_list.tsv` 都記錄 split。
- `prepare_data.py` 直接沿用這個 split，並檢查跨 split identity 交集為零。

僅按 synthetic brain 隨機切分是不夠的，因為同一原始 neuron 可能出現在多顆合成腦；
舊版 8/1/1 brain-level split 已停用。

## 環境

目前 DGX Spark 上已建立獨立環境：

```bash
conda activate neuron-seg
```

重新建立環境：

```bash
conda env create -f environment.yml
conda activate neuron-seg
```

此機器使用 `linux-aarch64`。環境中的 PyTorch 2.10.0、CUDA 13.0 已驗證可辨識
NVIDIA GB10。

## 執行流程

### 1. 預處理與資料分析

壓縮 NIfTI 不適合大量隨機 patch 讀取。以下命令會轉成 z/y/x 排列的 NumPy memmap，
並預先建立 foreground/contact sampling centers：

```bash
python scripts/prepare_data.py \
  --input-dir leakage_safe_1_20000 \
  --cache-dir cache/leakage_safe_1_20000
python scripts/analyze_dataset.py \
  --cache-dir cache/leakage_safe_1_20000 \
  --output-dir reports/100brain-dataset
```

100 顆資料的預處理 cache 約需 88 GB，但能避免訓練期間反覆解壓 NIfTI。

### 2. 快速 smoke run

```bash
python scripts/train.py --config configs/100brain_smoke.yaml
python scripts/evaluate.py \
  --config runs/100brain_smoke/config.yaml \
  --checkpoint runs/100brain_smoke/best.pt \
  --split val \
  --output-dir reports/100brain-smoke
```

Smoke config 使用較小模型與 contact-centered ROI，目的為確認完整 pipeline 能跑完，
不是最終模型品質。

已有一組 50-epoch、約 33 秒可重現的展示結果：

```bash
python scripts/train.py --config configs/demo.yaml
```

實際全腦數值與產出位置整理在 [RESULTS.md](RESULTS.md)。

### 3. 正式 baseline

```bash
python scripts/train.py --config configs/100brain.yaml
python scripts/plot_training.py \
  --history runs/100brain/history.csv \
  --output reports/100brain-training.png
python scripts/evaluate.py \
  --config runs/100brain/config.yaml \
  --checkpoint runs/100brain/best.pt \
  --split val \
  --output-dir reports/100brain
```

正式設定每個 epoch 抽取 1,600 個 training patches，平均每顆 training brain
20 個 patches；validation 每顆 40 個 patches。50 epochs 後每顆 training brain
約會被抽到 1,000 個不同 patches。

若訓練中斷，可從最新 checkpoint 接續：

```bash
python scripts/train.py \
  --config configs/100brain.yaml \
  --resume runs/100brain/latest.pt
```

查看背景訓練狀態：

```bash
tmux attach -t neuron100_train
# Ctrl-b，再按 d 可離開但保持訓練
```

先用 ROI 調整 `foreground_threshold`、`affinity_threshold` 和
`min_instance_size`。可先在 validation ROI 執行 grid search：

```bash
python scripts/tune_postprocessing.py \
  --config runs/100brain/config.yaml \
  --checkpoint runs/100brain/best.pt \
  --all-cases \
  --foreground-thresholds 0.45,0.5,0.55,0.6 \
  --affinity-thresholds 0.3,0.4,0.5,0.6 \
  --min-instance-sizes 300,800,1500,3000 \
  --output-dir reports/100brain-tuning
```

若 ROI 參數在完整 validation brain 上產生過多碎片，可再執行一次
`--full-volume` search，並將 `--min-instance-sizes` 改成較大的候選值。這仍只使用
validation split：

```bash
python scripts/tune_postprocessing.py \
  --config runs/100brain/config.yaml \
  --checkpoint runs/100brain/best.pt \
  --full-volume \
  --min-instance-sizes 300,800,1500 \
  --output-dir reports/100brain-full-tuning
```

將 `best_thresholds.json` 中的數值用 CLI 套回評估。設定確認後才跑完整
validation volume：

```bash
python scripts/evaluate.py \
  --config runs/100brain/config.yaml \
  --checkpoint runs/100brain/best.pt \
  --split val \
  --all-cases \
  --full-volume \
  --foreground-threshold 0.6 \
  --affinity-threshold 0.4 \
  --min-instance-size 1500 \
  --no-save-probability \
  --output-dir reports/100brain-full
```

最後才用同一組 validation 選出的 threshold 跑 test split：

```bash
python scripts/evaluate.py \
  --config runs/100brain/config.yaml \
  --checkpoint runs/100brain/best.pt \
  --split test \
  --all-cases \
  --full-volume \
  --foreground-threshold 0.6 \
  --affinity-threshold 0.4 \
  --min-instance-size 1500 \
  --no-save-probability \
  --output-dir reports/100brain-full-test
```

`--no-save-probability` 仍會輸出 `prediction_labels.nii.gz` 和 `comparison.png`，
但不儲存大型 foreground probability volume。

### 4. Contact-boundary 模型（端到端腳本）

完整流程（訓練 → 訓練曲線 → validation ROI 掃 threshold（含 boundary_threshold）→
完整 val/test 評估 → boundary-gating on/off ablation）已封裝成單一腳本：

```bash
bash scripts/run_boundary_experiment.sh
```

腳本使用 `configs/100brain_boundary.yaml`（60 epochs、`predict_boundary: true`），輸出在
`runs/100brain_boundary/` 與 `reports/100brain-boundary/`。閾值只在 validation ROI 選定後
才套用到完整 val/test volume，test split 只評估一次。

手動跑訓練：

```bash
python scripts/train.py --config configs/100brain_boundary.yaml
```

先用 smoke config 確認 5-channel pipeline 能完整跑完：

```bash
python scripts/train.py --config configs/100brain_boundary_smoke.yaml
```

評估時用 `--boundary-gating on/off` 切換 boundary-gated agglomeration，
`--boundary-threshold` 覆寫閾值。

## 輸出

每次訓練會產生：

- `history.csv`：每 epoch 的 loss、foreground 與 affinity metrics。
- `best.pt`：validation loss 最低的 checkpoint。
- `latest.pt`：最新 checkpoint。
- `config.yaml`：實際執行設定。

每次評估會產生：

- `metrics.json`：voxel-level 和 instance-level metrics。
- `prediction_labels.nii.gz`：預測 instance label volume。
- `foreground_probability.nii.gz`：foreground probability。
- `comparison.png`：selected slice 與 MIP 的 ground truth/prediction 比較。
- `metrics.csv` / `summary.json`：使用 `--all-cases` 時的 per-case 和 aggregate
  指標。

## 指標解讀

- `voxel_accuracy`：受大量背景影響，只能作為輔助。
- `voxel_precision/recall/f1/dice/iou`：foreground segmentation 品質。
- `instance_precision/recall/f1_50`：prediction 與 ground truth 在 IoU 0.5 下的一對一配對。
- `panoptic_quality_50`：同時考慮 recognition 與 matched instance IoU。
- `aggregated_jaccard_index`：instance-aware 的整體 overlap。
- `split_object_count`：一個 ground-truth neuron 被切成多個 prediction。
- `merge_object_count`：多個 ground-truth neurons 被合成一個 prediction。

對這份資料而言，`merge_object_count` 和 contact-centered ROI 圖最能反映模型是否
真的學會分開互相接觸的 neurons。

## 建議實驗順序

1. 跑 `100brain_smoke` config，確認資料、CUDA、loss 與 checkpoint 全部正常。
2. 用 `100brain` config 訓練 50 epochs。
3. 在 validation ROI 調整兩個 probability thresholds。
4. 固定 thresholds 後跑完整 validation brain。
5. 最後只對 test brain 評估一次，避免反覆以 test set 調參。
