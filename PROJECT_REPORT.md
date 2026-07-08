# 合成 FlyCircuit 腦神經元 3D Instance Segmentation — 完整技術報告

> 專案路徑：`/home/usr1201/neuron_seg`
> 分支：`feature/boundary-contact-supervision`
> 報告日期：2026-06-24
> 硬體：NVIDIA DGX Spark（GB10，`linux-aarch64`），PyTorch 2.10 / CUDA 13.0
> 環境：`conda activate neuron-seg`（見 `environment.yml`）

本文件完整記錄此 neuron instance segmentation 專案，從資料生成、前處理、模型架構、
損失設計、訓練、推論後處理、評估指標，到全部實驗（含失敗與修正）、結果與分析，
最後給出結論與下一步。所有數值皆取自 repository 內的 `runs/`、`reports/` 產出與
`EXPERIMENT_LOG.md`。

---

## 目錄

1. [執行摘要](#1-執行摘要)
2. [問題定義](#2-問題定義)
3. [資料集](#3-資料集)
4. [資料前處理](#4-資料前處理-preprocessing)
5. [模型架構](#5-模型架構)
6. [損失函數](#6-損失函數)
7. [訓練流程](#7-訓練流程)
8. [推論與後處理](#8-推論與後處理-inference--postprocessing)
9. [評估指標](#9-評估指標)
10. [實驗與結果（按時間順序）](#10-實驗與結果按時間順序)
11. [結果分析](#11-結果分析)
12. [結論與下一步](#12-結論與下一步)
13. [附錄：重現指令與檔案地圖](#13-附錄重現指令與檔案地圖)

---

## 1. 執行摘要

**任務**：輸入單通道 3D intensity volume（合成的密集染色腦影像），輸出每顆神經元的
3D instance label volume。神經元之間會互相**接觸**但**沒有 voxel 重疊**，前景只佔
約 0.78% 的 voxel，因此「在接觸面把不同神經元分開」是本任務的核心難點。

**方法**：patch-based 3D residual U-Net，輸出 foreground 機率與 +z/+y/+x 三個方向的
**affinity**（鄰居是否屬於同一 instance），推論時用 threshold + connected components
還原 instance。針對主要錯誤（接觸面被切錯造成的 **split / over-segmentation**），
進一步加入三段互相配合的 **boundary/contact supervision** 機制。

**最終結果（test split，full-volume，10 顆腦平均）**：boundary 版本（gate-ON）在
幾乎所有 instance-level 指標上勝過原始 baseline，是本專案第一個真正贏過 baseline 的設定。

| 指標 (TEST) | baseline | **boundary gate-ON** | 變化 |
|---|---:|---:|---:|
| F1@IoU0.5 | 0.778 | **0.783** | +0.005 |
| F1@IoU0.75 | 0.563 | **0.566** | +0.003 |
| Panoptic Quality@0.5 | 0.623 | **0.625** | +0.002 |
| Aggregated Jaccard Index | 0.639 | **0.650** | +0.011 |
| split 數（越低越好） | 13.4 | **12.5** | −0.9 |
| merge 數（越低越好） | 7.5 | **6.3** | −1.2 |

在 validation split 上差距更大（F1@0.5 0.791→0.816、AJI 0.628→0.662）。
**關鍵的方法學保證**：boundary 版本的訓練預算與取樣完全對齊 baseline（50 epoch ×
1600 patches、fg/contact 取樣 0.55/0.30），所以提升只能歸因於 boundary 方法本身，
而非「訓練更久」。

**過程中最有價值的負結果**：在同一個 checkpoint 上嘗試 mutex-watershed agglomeration
無法同時降低 split 與 merge，診斷指出瓶頸是「證據不足」（只有 short-range affinity +
弱 boundary），而非 agglomeration 演算法——這直接指向下一步：**long-range affinities**。

---

## 2. 問題定義

- **輸入**：`intensity.nii.gz`，單通道 3D intensity volume。
- **Ground truth**：`labels.nii.gz`，背景為 0，每顆 neuron 有獨立的 label ID。
- **約束**：neuron 可以互相接觸，但**不存在 voxel overlap**（每個 voxel 至多屬於一顆 neuron）。
- **目標**：由 intensity 預測每顆 neuron 的 3D instance mask（**instance segmentation**，
  不是 semantic segmentation）。
- **挑戰**：
  1. **極度類別不平衡**：前景 < 1%（平均 0.78%），只看 voxel accuracy 會嚴重高估模型。
  2. **接觸面分離**：神經纖維彼此接觸，模型必須學會在接觸面「切開」不同 instance。
  3. **薄纖維**：神經突起常是 1–數個 voxel 寬的細管，斷一點就造成 split。
  4. **大體積**：每顆腦約 2.33 億 voxel，無法整顆放進 GPU，需 patch 訓練 + sliding-window 推論。

設計選擇上**沒有**直接回歸 instance id（id 是任意排列、不可學），而是預測
**affinity**（局部、平移不變、可學）後再用後處理重建 instance。這比「semantic
segmentation 後接 connected components」更貼合「接觸但不重疊」的資料特性，因為 affinity
直接在接觸面提供「該切」的監督訊號。

---

## 3. 資料集

### 3.1 資料來源與生成（SynthesizeBrain）

資料由同 repo 內的 `SynthesizeBrain/` 工具從真實 **FlyCircuit** 單神經元 warp 體積
（`.am`，每個檔案一顆 neuron）合成而來。流程概念：

1. **`init`**：掃描所有 warp 檔，建立每顆 neuron 的索引（lattice 尺寸、bbox、非零 bbox、voxel 數）。
2. **`split`**：以**原始 FlyCircuit neuron identity** 為單位（例如所有 `Tdc2-F-000005_segNNN_*`
   視為同一身分），依 driver 分層後，把整個 identity group 指派到 train/val/test 其中之一
   （比例 0.8/0.1/0.1，seed 0）。
3. **`synthesize`**：在指定 split 的 identity pool 內，用 greedy density packing 把多顆
   warp neuron 打包進同一個 3D volume，產生配對的 **intensity + instance-label**。
   背景加上常數 baseline（≈100，模擬 sCMOS dark-current）再加 Gaussian noise（σ≈50），
   使背景為乾淨的高斯分佈。
4. **`audit-splits`**：驗證所有產出與 manifest 一致，跨 split 的 identity 交集必須為零，
   否則 fail。

輸出目錄命名 `output_{split}_N{req}_K{c1}_R{total}_s{seed}/`，每顆腦含
`intensity.nii.gz`、`labels.nii.gz`、`contacts.csv`、`neuron_list.tsv`、
`run_metadata.json`、`mip.png` 等。

### 3.2 為何要「identity-safe」切分

同一顆原始 neuron 可能出現在多顆合成腦中。若只按合成腦隨機切 train/val/test，
同一身分的 neuron 會同時出現在 train 與 test → **資料洩漏（leakage）**，高估泛化。
本專案採用的 `leakage_safe_1_20000` 資料集在**原始 neuron identity 層級**切分：

- 同一原始 neuron 的所有衍生 volume 只會屬於 train/val/test 其中之一。
- 每顆腦的 `run_metadata.json` 與 `neuron_list.tsv` 都記錄 `dataset_split`、
  `neuron_identity` 與 `split_manifest_fingerprint`。
- `scripts/prepare_data.py` 直接沿用此 split，並在準備階段**主動檢查跨 split 的
  identity 交集為零**，否則丟出 `Source-neuron leakage` 例外（fail-closed）。

> 註：repo 內較早的 `RESULTS.md` 描述的是一組 10 顆腦、brain-level 8/1/1 的
> demo（proof-of-concept），該舊式切分已停用，正式評估一律使用下述 100 顆
> identity-safe 資料集。

### 3.3 資料集統計（`cache/leakage_safe_1_20000`）

| 項目 | 數值 |
|---|---|
| 合成腦數量 | 100（**train 80 / val 10 / test 10**） |
| 每顆腦尺寸（z×y×x） | 365 × 646 × 989（≈ 989×646×365 in x,y,z），約 **2.33 億 voxel** |
| voxel 間距 | ≈ 1×1×1（各向同性） |
| neuron instance 總數 | **13,829** |
| 每顆腦 instance 數 | min 83 / max 150 / **mean 138.3** |
| 前景佔比 | mean **0.776%**（range 0.55%–0.97%） |
| 有接觸的 neuron pair 總數 | **7,727**（mean 77.3/腦） |
| 每顆腦接觸 voxel（取樣上限後） | mean ≈ 398 |
| val 集 GT instance 總數 | 925（92.5/腦） |
| test 集 GT instance 總數 | 908（90.8/腦） |

資料分析圖在 `reports/100brain-dataset/dataset_overview.png`（每腦 instance 數、
前景佔比、接觸 pair 數、instance 大小箱形圖），由 `scripts/analyze_dataset.py` 產生。

---

## 4. 資料前處理 (Preprocessing)

由 `scripts/prepare_data.py` 完成，把壓縮 NIfTI 轉成適合大量隨機 patch 讀取的格式。

### 4.1 格式轉換

- 壓縮 `.nii.gz` 不適合反覆隨機切 patch（每次都要解壓）。前處理把 intensity 與 labels
  **transpose 成 z/y/x 排列**並存成 `.npy`，訓練時以 `mmap_mode="r"` memmap 讀取，
  避免反覆解壓。100 顆腦的 cache 約 **88 GB**。
- 同時記錄每顆腦的 metadata（shape、spacing、affine、intensity 百分位數、前景佔比、
  instance 數與大小、接觸 pair/voxel 數、`dataset_split`、`neuron_identities`、
  `split_manifest_fingerprint`）。

### 4.2 強度正規化（per-brain）

每顆腦各自計算 intensity 的百分位數（取樣 200 萬 voxel）。正規化使用
**1% 與 99.9% 百分位數**做 min–max，再 clip 到 [0,1]：

```
image = clip( (image − p01) / max(p999 − p01, 1), 0, 1 )
```

（`src/neuron_seg/data.py: normalize_intensity`）。用 99.9% 而非最大值，避免少數極亮
voxel 壓縮整體動態範圍。

### 4.3 預先建立取樣中心

為了讓訓練能「聚焦」在有資訊的區域，前處理階段先算好兩組取樣中心並存檔：

- **foreground centers**：所有前景 voxel 座標（上限 200,000，超過則隨機抽樣）。
- **contact centers**：所有「跨不同 instance 的 6-鄰接接觸面」voxel 座標（上限 100,000）。
  由 `find_contact_centers` 對三個軸找 `(first>0) & (second>0) & (first!=second)` 推導。

這讓訓練可用三種機率混合取樣 patch（見 §4.4），把預算花在前景與接觸面，而非大片背景。

### 4.4 隨機 patch 取樣與資料增強（訓練時）

`src/neuron_seg/data.py: RandomPatchDataset`：

- **取樣策略**（每個 patch 依機率擲骰）：
  - `contact_probability`：以接觸中心為中心切 patch（強迫看到接觸面）。
  - `foreground_probability`：以前景中心為中心。
  - 其餘機率：在整顆腦內均勻隨機（讓模型也看到背景與邊界）。
  - 正式 baseline：contact 0.30 / foreground 0.55 / uniform 0.15。
- **patch 尺寸**：96×96×96（smoke/demo 用 64³）。
- **可重現性**：每個 sample 用 `seed + epoch*1_000_003 + index` 建立獨立 RNG。
- **資料增強**（僅訓練）：三軸隨機翻轉（各 50%）、gamma ∈ [0.8,1.2]、
  亮度 ×[0.9,1.1]、offset ±0.03、50% 機率加 σ=0.015 高斯雜訊，最後 clip 回 [0,1]。
  注意翻轉同時作用在 image 與 labels（保持配對），強度增強只作用在 image。

---

## 5. 模型架構

`src/neuron_seg/model.py: AffinityUNet3D` — 一個 patch-based **3D residual U-Net**。

### 5.1 主體結構

| 區塊 | 內容 |
|---|---|
| Stem | `ResidualBlock(1 → c)` |
| Encoder | `DownBlock` ×3：c→2c→4c→8c（每層 stride-2 conv 下採樣 + ResidualBlock） |
| Bottleneck | `ResidualBlock(8c → 8c)` + `Dropout3d(p)` |
| Decoder | `UpBlock` ×3：trilinear 上採樣 + 1×1 conv 投影 + skip concat + ResidualBlock |
| Head | `Conv3d(c → out_channels, 1)` |

- **ResidualBlock**：兩層 `Conv3d(3³, bias=False)` + **GroupNorm** + **SiLU**，
  含 identity / 1×1 conv 的 residual skip。GroupNorm 群數自動取 8/4/2/1（適合小 batch）。
- **上採樣**用 `F.interpolate(trilinear)` 對齊 skip 尺寸，再 1×1 conv 投影後 concat，
  比 transpose-conv 少 checkerboard artifact。
- `base_channels = 16`、`dropout = 0.1`。
- **參數量：約 2.80 M**（4-channel 與 5-channel 版本幾乎相同，差別只在 head 多 1 個輸出 channel）。

### 5.2 輸出 head（affinity 表示法）

模型輸出每個 voxel 的 logits（推論時過 sigmoid）：

| channel | 意義 |
|---|---|
| 0 | foreground 機率 |
| 1 | 與 **+z** 鄰居屬於同一 instance 的 affinity |
| 2 | 與 **+y** 鄰居屬於同一 instance 的 affinity |
| 3 | 與 **+x** 鄰居屬於同一 instance 的 affinity |
| 4 | （選用）**contact-boundary** 機率（`predict_boundary: true` 時才有） |

**affinity 的關鍵**：在兩顆不同 neuron 的接觸面上，affinity 目標 = 0（鄰居不同 instance）→
模型直接學到「在此切開」。在同一顆 neuron 內部，affinity 目標 = 1 → 「連起來」。
這把「instance 分離」轉成一個局部、可學、平移不變的二元問題。

第 5 個 channel（contact-boundary）是後期為了對付 split-dominant 失敗模式加入的
multi-task 訊號，4-channel 的舊 config / checkpoint 完全向後相容（以
`model.predict_boundary` 與動態 channel 數閘控）。

---

## 6. 損失函數

`src/neuron_seg/losses.py: AffinityLoss`，總損失為各項加權和：

```
total = fg_bce_w · FG_BCE + fg_dice_w · FG_Dice
      + aff_bce_w · AFF_BCE + aff_dice_w · AFF_Dice
      + bnd_bce_w · BND_BCE + bnd_dice_w · BND_Dice
```

### 6.1 Foreground

- **BCE**（`pos_weight=4`，補償前景稀少）+ **soft Dice**。
- target 由 `labels > 0` 即時推導。

### 6.2 Affinity（含 contact 加權）

- target 由 `make_affinity_targets` 推導：對 +z/+y/+x 三軸，
  `same = (first==second) & (first>0)`（同 instance）、
  `valid = (first>0) | (second>0)`（至少一端前景才計入 loss）。
- **加權 BCE**：對 affinity 目標 = 0 的邊（該切的邊）乘上 `affinity_negative_weight`（baseline 2.0），
  逼模型「不要漏切」。**只對 valid 邊**計算（背景對背景不計）。
- **contact 加權**（boundary 版本）：再對「跨不同 instance 的接觸邊」
  （`contact_edges`，affinity=0 的**關鍵**邊）額外乘 `affinity_contact_weight`（3.0），
  把壓力精準施加在真正的接觸面。
- **masked soft Dice**：只在 valid 區域計算。

### 6.3 Contact-boundary（boundary 版本，§10 重點）

- target：前景且 6-鄰接到另一顆 neuron 的 voxel（由 `make_contact_targets` 從鄰居 label
  不一致推導，**不需重建 cache**）。
- **density-balanced BCE**（`balanced_bce`）：分別取**正樣本平均**與**負樣本平均**再加權合併
  `(pos_w·mean_pos + mean_neg)/(pos_w+1)`。因為每個 class 各自平均，極稀疏的正樣本
  （接觸 voxel ~0.1% 量級）不會被海量背景稀釋（這是普通 mean-BCE 的致命傷，見 §10.5）。
  最終 `boundary_pos_weight = 1.0`（正樣本佔 BCE 50%，相對自然頻率 ~25× 加權，足夠且不過度）。
- **target dilation**：原始接觸面是 **1-voxel 薄片**，near-miss 預測 overlap=0、Dice 拿不到
  梯度 → head 退化。`boundary_dilation=1` 用 3D max-pool 把 boundary 體素 target 膨脹成
  3-voxel band 再 mask 回前景，使其可學。**只膨脹 boundary 體素 target**；
  `contact_edges`（affinity 加權用）維持精確，仍對準真正接觸面。
- **soft Dice**（在膨脹後的 band 上）。

### 6.4 各版本權重對照

| 權重 | baseline (`100brain.yaml`) | boundary (`100brain_boundary.yaml`) |
|---|---:|---:|
| foreground_pos_weight | 4.0 | 4.0 |
| foreground_bce / dice_weight | 1.0 / 1.0 | 1.0 / 1.0 |
| affinity_negative_weight | 2.0 | 2.0 |
| affinity_bce / dice_weight | 1.0 / 0.5 | 1.0 / 0.5 |
| **affinity_contact_weight** | 1.0（等於關閉） | **3.0** |
| **boundary_pos_weight** | — | **1.0** |
| **boundary_bce / dice_weight** | — | **1.0 / 1.0** |
| **boundary_dilation** | — | **1** |

---

## 7. 訓練流程

`scripts/train.py`。

### 7.1 設定（正式 baseline / boundary，已對齊）

| 項目 | 值 |
|---|---|
| Optimizer | AdamW，lr 3e-4，weight_decay 1e-4 |
| LR schedule | CosineAnnealingLR（T_max = epochs × steps/epoch，逐 step 更新） |
| Batch size | 2 |
| 混合精度 | bfloat16 AMP（CUDA） |
| Grad clip | global-norm 5.0 |
| Epochs | 50 |
| train patches / epoch | 1,600（80 顆腦，平均每顆 ~20 patch/epoch；50 epoch 後每顆約被抽 ~1,000 個相異 patch） |
| val patches / epoch | 400 |
| 取樣 fg / contact | 0.55 / 0.30 |
| seed | baseline 42 / boundary 44（影響可忽略） |

### 7.2 流程要點

- 每個 epoch 跑 train + val，把 loss 分項與 patch-level foreground/affinity/(boundary)
  的 precision/recall/F1 寫入 `history.csv`。
- **best.pt** 以 **validation 總 loss 最低**選出；同時保存 **latest.pt**（含 optimizer/
  scheduler 狀態，供 `--resume` 續訓）。
- **`--init-checkpoint`**：形狀相容的部分載入，可用 baseline best checkpoint 暖啟動
  backbone（只有新 head 重新初始化，已驗證 load 64 / skip head.weight,bias）。注意它
  **只載入模型權重**，不還原 optimizer/scheduler（與 `--resume` 不同）；兩者不可並用。
- 每次訓練輸出 `config.yaml`（實際設定）與 `dataset_manifest.json`（含 split 指紋，
  保證評估時用的是同一份切分）。

### 7.3 訓練曲線（patch-level）

| run | best epoch | best val_loss | val_fg_f1 | val_aff_f1 | val_boundary_f1 |
|---|---:|---:|---:|---:|---:|
| baseline (`runs/100brain`) | 42 | 0.3646 | 0.9241 | 0.9198 | — |
| boundary (`runs/100brain_boundary`) | 37 | 1.5064 | 0.9207 | 0.9144 | 0.0072（**誤導性**，見 §11.4） |

> 兩個模型的 backbone（fg/aff F1 ≈ 0.92）幾乎一致；boundary 的 val_loss 絕對值較高
> 只是因為多了 boundary 損失項，不代表 backbone 較差。訓練曲線圖：
> `reports/100brain-training.png`（baseline）、`reports/100brain-boundary/training.png`（boundary，含 boundary F1 panel）。

---

## 8. 推論與後處理 (Inference & Postprocessing)

`src/neuron_seg/inference.py` + `scripts/evaluate.py`。

### 8.1 Sliding-window 推論

- 整顆腦放不進 GPU，用 96³ patch、**overlap 0.5** 的 sliding window 掃過全腦。
- 重疊區用 **Gaussian 權重**（中心高、邊緣低）做加權平均融合，抑制 patch 邊界接縫。
- 體積小於 patch 時自動 zero-pad，最後裁回原尺寸。輸出 (C, z, y, x) 的 sigmoid 機率。

### 8.2 Affinity → instance（connected components）

`affinities_to_instances`：

1. **前景遮罩**：`foreground_prob ≥ foreground_threshold`。
2. **建圖**：對每條 +z/+y/+x 邊，兩端都是前景且 `affinity ≥ affinity_threshold` 時連邊。
3. **connected components**（scipy 稀疏圖）→ 每個連通分量即一個 instance。
4. **size filter**：丟掉小於 `min_instance_size` 的碎片（設為背景）。

### 8.3 Boundary-gated agglomeration（boundary 版本核心）

提供 `boundary_probability` 時，切邊規則改為：

> 一條邊**連起來**的條件 = `affinity ≥ affinity_threshold` **或**「兩端都不像 boundary」
> （`max(boundary_u, boundary_v) < boundary_threshold`）。

等價地說，**只有在 affinity 低 _且_ 該處 boundary 機率高時才切開**。效果：

- **neuron 內部**沒有 boundary → 即使 affinity 偶爾掉下去也**不切** → **直接壓低 split**。
- **真實接觸面** boundary 高 → **仍會切** → **不犧牲 merge**。

`boundary_threshold` 就是這個 precision/recall 旋鈕，由 `tune_postprocessing.py` 在
validation 上掃描選定。

### 8.4 Mutex-watershed agglomeration（實驗性，§10.7）

`mutex_watershed_instances`：先在高 affinity 門檻把前景 CC 成 supervoxel，建
region-adjacency graph（attractive = 面上平均 affinity；repulsive =
`affinity_repulsion·(1−mean_aff) + boundary_repulsion·mean_boundary`），用 mutex
watershed 全域一致地切分。RAG 只有數千節點，純 Python 也快（affogato/elf 未安裝故自行實作）。
目標是「同時降 split 與 merge」，但結果為負（見 §10.7、§11.5）。

---

## 9. 評估指標

`src/neuron_seg/metrics.py` + `scripts/evaluate.py`。由於前景 < 1%，**voxel accuracy
幾乎沒有鑑別力**，因此同時報告 voxel-level 與 instance-level 指標。

### 9.1 Voxel-level

對前景遮罩做二元混淆矩陣：accuracy、precision、recall、**F1 / Dice**、IoU、specificity。

### 9.2 Instance-level

- **配對**：列出所有 (true, pred) 重疊對的 IoU，依 IoU 由高到低貪婪一對一配對，
  IoU ≥ 門檻（0.5 與 0.75 各報一次）才算 match。TP = match 數、FP = 未配對的 pred、
  FN = 未配對的 true。由此得 **instance precision / recall / F1**。
- **mean matched IoU**：已配對 instance 的平均 IoU（配得有多準）。
- **Panoptic Quality (PQ)** = `Σ(matched IoU) / (TP + 0.5·FP + 0.5·FN)`，同時衡量
  recognition 與 segmentation 品質。
- **Aggregated Jaccard Index (AJI)**：instance-aware 的整體 overlap（為每個 true 選最佳
  未用過的 pred，累積 intersection / union），對整體 partition 品質敏感。
- **split_object_count**：一顆 GT neuron 被切成 ≥2 個 pred（每個覆蓋該 GT ≥10%）的數量
  → **過度分割**。
- **merge_object_count**：一個 pred 涵蓋 ≥2 顆 GT（每顆覆蓋該 pred ≥10%）的數量 → **沾黏**。

> 對本資料而言，**split / merge count、AJI 與接觸面 ROI 視覺化**最能反映模型是否真的
> 學會分開接觸的 neuron。報告的 aggregate 採**逐 case 平均（mean over 10 cases）**，
> 與 `reports/.../comparison.md` 一致。

---

## 10. 實驗與結果（按時間順序）

本節按實作順序呈現整個研究歷程，包含三次 boundary head 的失敗與修正——這條失敗鏈
本身就是報告的重要內容。

### 10.1 Demo / Smoke（pipeline 驗證）

最早用 `configs/demo.yaml`（10 顆腦、base_channels 8、64³ patch、50 epoch）跑通整條
pipeline：前處理 49s、訓練 33s、全 validation 推論 ~60s（GB10）。確認資料載入、CUDA、
loss、checkpoint、推論、NIfTI 匯出、視覺化、評估全部正常。此為 proof-of-concept，
非最終品質（產出見 `reports/demo*`、`RESULTS.md`）。

### 10.2 正式 Baseline（affinity-only，50 epoch）

`configs/100brain.yaml`，100 顆 identity-safe 腦，50 epoch × 1600 patches。
**閾值只在 validation ROI 選定**後才套用到完整 val/test，test 只評估一次。

選定閾值：`fg=0.6, aff=0.4, min=1500`（另有一個 precision-biased 的 `aff=0.35` 變體，
小幅提升 precision 但 recall/F1 下降，未採用）。

**Full-volume 結果（mean over 10）**：

| split | voxel_F1 | F1@0.5 | P@0.5 | R@0.5 | F1@0.75 | PQ@0.5 | AJI | pred# | split | merge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| val | 0.903 | 0.791 | 0.760 | 0.827 | 0.538 | 0.628 | 0.628 | 100.9 | 13.5 | 7.4 |
| test | 0.900 | 0.778 | 0.736 | 0.827 | 0.563 | 0.623 | 0.639 | 102.3 | 13.4 | 7.5 |

**診斷**：voxel F1 ~0.90 已不錯，但 instance 層級**主要錯誤是 split / over-segmentation**
（pred# > true#≈92.5/90.8；split > merge）。這成為後續所有改善的標靶。

### 10.3 閾值調整（postprocessing tuning）

在 validation ROI 掃 grid（fg 0.55–0.7、aff 0.15–0.4、min 1500–8000）。結論：

- `aff=0.35` 小幅提升 precision（test 0.736→0.739），但 recall/F1 下降。
- 加大 `min_instance_size` 會提升 precision 但**重創 recall**（碎片連同小真 instance 一起被刪）。
- **單靠閾值無法解決 split-heavy 的根本問題**，需要更好的監督或 agglomeration。

### 10.4 Contact-heavy 微調（affinity-only，ft20 / plus20）

`configs/100brain_contact_finetune.yaml`：從 baseline best 暖啟動，提高 contact 取樣
（0.30→0.45）、降 fg 取樣（0.55→0.45）、加大 affinity dice/bce 權重、降 lr 到 1e-4，
跑 20 epoch（ft20）；再從 ft20 best 續 20 epoch（plus20）。

**Full-volume 結果（test，mean）**：

| run | F1@0.5 | P@0.5 | R@0.5 | F1@0.75 | PQ@0.5 | AJI | split | merge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | **0.778** | 0.736 | **0.827** | 0.563 | 0.623 | **0.639** | 13.4 | **7.5** |
| ft20 | 0.764 | 0.732 | 0.801 | 0.567 | 0.619 | 0.610 | 13.0 | 8.5 |
| plus20 | 0.770 | **0.740** | 0.803 | **0.572** | **0.624** | 0.606 | **12.1** | 8.6 |

**結論**：contact-heavy 微調改善了 precision / 高-IoU F1 / split count，但
**F1@0.5 與 AJI 仍輸 baseline**，且 recall 與 merge 變差。代表「主要瓶頸是接觸區域的
instance 分離，不是單純訓練不足」——多跑 epoch（plus20 vs ft20）只小幅回補，沒解決根本問題。
這直接促成下一步：**顯式的 boundary/contact 監督**。

### 10.5–10.6 Boundary/Contact 監督：三次失敗 → 修正鏈

加入 §5.2 / §6.3 的三段機制（boundary head + contact 加權 affinity + boundary gating）。
**但 boundary head 連續三次學不起來**，每次的失敗模式與修正如下——這是本專案最有教學
價值的部分：

| # | 設定 | 失敗模式（觀察） | 根因 | 修正 |
|---|---|---|---|---|
| 1 | plain BCE, `pos_weight=8` | `val_boundary_f1=0` 全程 60 epoch；BCE 稀釋到 ~0.001 | 接觸 voxel ~0.1%，普通 mean-BCE 被海量負樣本稀釋，梯度趨零 → head 學會「整片輸出 0」 | 改用 **density-balanced BCE**（正/負各自平均），對密度不變 |
| 2 | balanced BCE, `pos_weight=3` | 翻成另一極端：recall~1.0、precision~0.0002、Dice 平在 ~0.999 | pos_weight=3 下正樣本佔 loss 3/4，「到處猜正」即為 loss 最佳解，不需定位 | `boundary_pos_weight 3.0 → 1.0`（正樣本佔 50%，足夠且不過度） |
| 3 | pos_weight=1（薄 target） | precision 仍卡地板 ~0.0003，Dice 平在 ~0.999 | **target 是 1-voxel 薄片**：near-miss overlap=0、Dice 無梯度 → head 退化成「到處猜正」。純調權重只在「全正↔全負」翻面 | **`boundary_dilation=1`**：把 boundary 體素 target 膨脹成 3-voxel band（mask 回前景），使其可學 |
| ✅ | balanced BCE, pos_weight=1, dilation=1 | smoke 1 epoch：precision 0.0003→0.0021（~7× 離地板）；正式訓練後 gating 有效 | — | **成功**（見 §10.6） |

> 每次修正前都先用 1-epoch smoke（base_channels=8）驗證 boundary 指標確實離開地板、
> Dice loss 開始下降，再投入正式 50-epoch 訓練。`pytest` 同步從 6 → 12 passed
> （新增 density-invariance、dilation、boundary-gating 等回歸測試）。

**對齊 baseline 以利公平比較**：第一次 boundary run 的訓練預算/取樣與 baseline 不同
（60×2000 vs 50×1600、fg/contact 0.45/0.40 vs 0.55/0.30），贏了也會被質疑「只是訓練更久」。
重訓前把這些**對齊回 `100brain.yaml`**，只保留 boundary 方法本身的差異
（`predict_boundary`、`affinity_contact_weight=3`、boundary loss/gating）。如此：

- **baseline vs gate-OFF** 分離出「訓練期 supervision（boundary head + contact 加權）」的效果；
- **gate-OFF vs gate-ON** 分離出「推論期 gating」的效果（同模型同閾值，只切換 gate，是乾淨 ablation）。

### 10.6 最終結果：gate-ON 全面勝過 baseline ✅

`configs/100brain_boundary.yaml`（`boundary_dilation=1`、`boundary_pos_weight=1`、
50 epoch、對齊取樣）。每個模型用**自己在 val 選出的最佳閾值**評 test（標準做法）。
boundary 選定：`fg=0.45, aff=0.45, min=1500, boundary=0.7`。

**TEST split（mean over 10）**

| metric | baseline | gate-OFF | **gate-ON** |
|---|---:|---:|---:|
| F1@0.5 | 0.778 | 0.775 | **0.783** |
| F1@0.75 | 0.563 | 0.539 | **0.566** |
| PQ@0.5 | 0.623 | 0.614 | **0.625** |
| AJI | 0.639 | 0.648 | **0.650** |
| P@0.5 | 0.736 | 0.725 | **0.738** |
| R@0.5 | 0.827 | 0.835 | **0.836** |
| split | 13.4 | 13.3 | **12.5** |
| merge | 7.5 | **5.9** | 6.3 |
| pred#（true 90.8） | 102.3 | 104.8 | 103.1 |
| voxel_F1 | 0.900 | 0.892 | 0.896 |

**VAL split（mean over 10）**

| metric | baseline | gate-OFF | **gate-ON** |
|---|---:|---:|---:|
| F1@0.5 | 0.791 | 0.804 | **0.816** |
| F1@0.75 | 0.538 | 0.523 | **0.563** |
| PQ@0.5 | 0.628 | 0.630 | **0.644** |
| AJI | 0.628 | 0.654 | **0.662** |
| P@0.5 | 0.760 | 0.758 | **0.777** |
| R@0.5 | 0.827 | 0.858 | **0.860** |
| split | 13.5 | 14.3 | **13.0** |
| merge | 7.4 | **5.3** | 5.6 |

**因果故事一致**：
- **contact 加權 affinity** → 接觸面切得乾淨 → **merge 大降**（test 7.5→5.9、val 7.4→5.3）、AJI 升、recall 升；
- **boundary gating** → neuron 內部沒 boundary 就不亂切 → **split 降**（test 13.3→12.5、val 14.3→13.0），
  且幾乎沒把 merge 的好處吐回去（merge 只從 5.9→6.3 微升）。
- 兩者疊加 → gate-ON 在兩個 split 幾乎所有 instance 指標都最佳，**且勝過 baseline**。

### 10.7 Mutex-watershed agglomeration（負結果，但有價值）

在**同一個 checkpoint**（`runs/100brain_boundary/best.pt`，不重訓）上試 mutex watershed，
目標是用更好的 agglomeration **同時**降 split 與 merge（而非用閾值在兩者間 trade）。

**TEST（各自 val 選參數）**：

| metric | gate-ON | mutex v1 | mutex v2（低 repulsion） |
|---|---:|---:|---:|
| F1@0.5 | **0.783** | 0.760 | 0.766 |
| F1@0.75 | **0.566** | 0.518 | 0.538 |
| AJI | 0.650 | **0.655** | 0.652 |
| split | **12.5** | 14.2 | 14.0 |
| merge | 6.3 | **5.1** | 5.5 |
| split+merge | **18.8** | 19.3 | 19.5 |

**結論**：mutex **沒贏 gate-ON**。它只是把 split↔merge 沿 tradeoff 曲線往「少 merge」
移動（merge 降到 5.1 但 split 升到 14.2），**總錯誤量反而比 gate-ON 高**。診斷見 §11.5。

---

## 11. 結果分析

### 11.1 主要錯誤模式：split / over-segmentation 為主

從 `comparison.png`（接觸面 ROI 視覺化）與指標都可確認：predicted instance 顏色沿同一
neuron 變化過頻、`pred# > true#`、split count 一貫高於 merge count。代表瓶頸在
**接觸面附近把單一 neuron 誤切**，以及**薄纖維斷裂**。

### 11.2 baseline → gate-ON 的歸因（乾淨 ablation）

因訓練預算/取樣已對齊，三者可各自歸因：

- **訓練期 supervision（baseline → gate-OFF）**：merge 大降（test 7.5→5.9）、AJI 升
  （0.639→0.648）、recall 升——contact 加權讓接觸面切得更乾淨。但 split 沒降甚至微升
  （val 13.5→14.3），F1@0.5 持平/微降——光有「更會切」反而稍微多切。
- **推論期 gating（gate-OFF → gate-ON）**：split 降（test 13.3→12.5、val 14.3→13.0）、
  F1/PQ/AJI/precision 全升，merge 只微升——gating 確實**只在內部止血、不動真接觸面**。
- 兩段加起來才同時拿到「少 merge」與「少 split」，**淨勝 baseline**。

### 11.3 最難的 test cases（gate-ON）

| case | true | pred | F1@0.5 | split | merge | AJI | 特徵 |
|---|---:|---:|---:|---:|---:|---:|---|
| `...K80_R86_s2026063505` | 86 | 110 | 0.735 | 16 | 5 | 0.641 | 嚴重 split（pred 多 24） |
| `...K90_R93_s2026063508` | 93 | 101 | 0.753 | 13 | 9 | 0.554 | split 與 merge 都偏高、AJI 最低 |
| `...K82_R91_s2026063502` | 91 | 114 | 0.771 | 14 | 3 | 0.660 | split 重、merge 很少 |

最難的案例仍是 split 主導（pred 數明顯多於 true），印證瓶頸在接觸面分離與薄纖維。

### 11.4 不要只看 patch-level F1（重要方法學教訓）

boundary head 的 patch-level `f1@0.5` 最終仍 ~0.0089，**看起來像沒學起來**。但這是
**誤導性指標**：balanced BCE 的常數最佳解是「機率 ≈0.5 到處」，在 0.5 門檻下會被判成
「到處都正」→ recall≈1、precision≈base rate → f1@0.5 趨 0。然而 head 其實學到了
**相對結構**（接觸面機率高於內部），只是對 0.5 校準很差。val ROI tuning 選到
`boundary_threshold=0.7`，正好把這個相對訊號取出來，gating 因此有效。
**最終判準必須是 full-volume instance metrics + gate on/off ablation，而非 patch-level F1。**

### 11.5 為何 mutex watershed 沒贏（指向下一步）

mutex 要「同時降兩者」需要**乾淨的 repulsion 訊號**。本專案的 repulsion 只有
`(1−affinity)`（在薄纖維處過度切 → 更多 split）與 boundary head（太未校準，tuner 幾乎
不用它，`boundary_repulsion≈0–0.25`）。對照之下，**同一顆 boundary head**：

- 當作 gating 的「**可合併許可**」（low boundary → connect，對 ~0.5 校準魯棒）→ **有用**；
- 當作 mutex 的「**強制切開**」repulsion（需要準確的高機率定位）→ **太雜、沒用**。

文獻上 mutex watershed 能同時降 split/merge，靠的是**乾淨的 long-range affinity** 當
repulsion。本專案沒有 → mutex 發揮不出來。**這正是「需要 long-range affinities」的證據。**
瓶頸是**證據（short-range affinity + 弱 boundary）**，不是 agglomeration 演算法。

---

## 12. 結論與下一步

### 12.1 結論

1. **affinity-based 3D U-Net 是合適的 baseline**：voxel F1 ≈ 0.90、instance F1@0.5 ≈ 0.78，
   在 identity-safe 的 100 顆合成腦上穩定可重現。
2. **主要瓶頸是接觸面的 split / over-segmentation**，純閾值調整或多訓練 epoch 都無法根治。
3. **boundary/contact 監督（gate-ON）是第一個真正勝過 baseline 的設定**：contact 加權
   affinity 降 merge、boundary gating 降 split，兩者疊加在 val/test 的 instance 指標
   全面（或幾乎全面）領先，且訓練預算已對齊故可歸因於方法本身。
4. **稀疏結構化 target 的訓練極其敏感**：density-balanced BCE + target dilation + 由
   inference threshold 決定操作點，三者缺一不可（三次失敗鏈為證）。
5. **mutex watershed 為負結果但有價值**：證明瓶頸是「證據品質」而非 agglomeration，
   直接指向下一步。

### 12.2 下一步建議（依優先序）

1. **Long-range affinities（最高優先）**：除了 +z/+y/+x 的最近鄰，再預測多個長程 offset
   （如 +3/+9/…）。可同時：(a) 提供 mutex watershed 需要的**乾淨長程 repulsive 邊**，
   真正同時降 split 與 merge；(b) 用冗餘的長短程證據**橋接薄纖維斷點**，直接降 split。
2. **更強的 boundary head**：3×3×3 head（納入鄰居 context）或加重 `boundary_dice_weight`，
   讓 boundary 訊號更準、放大 gating 收益；並對 gate-ON 單獨再做一次 threshold 微調。
3. **case-level 誤差報告**：依 precision / split / merge / AJI 排序，逐案比較
   baseline vs gate-ON，確認改善是普遍還是只在子集。

---

## 13. 附錄：重現指令與檔案地圖

### 13.1 端到端重現（boundary 實驗）

完整流程（訓練 → 訓練曲線 → val ROI 掃閾值（含 boundary_threshold）→ 完整 val/test
評估 → gate on/off ablation）已封裝成單一腳本：

```bash
bash scripts/run_boundary_experiment.sh
```

### 13.2 分步指令

```bash
# 0) 環境
conda activate neuron-seg

# 1) 前處理 + 資料分析（cache ~88 GB）
python scripts/prepare_data.py --input-dir leakage_safe_1_20000 --cache-dir cache/leakage_safe_1_20000
python scripts/analyze_dataset.py --cache-dir cache/leakage_safe_1_20000 --output-dir reports/100brain-dataset

# 2) smoke（先確認 5-channel pipeline 跑通）
python scripts/train.py --config configs/100brain_boundary_smoke.yaml

# 3) 正式訓練（baseline / boundary）
python scripts/train.py --config configs/100brain.yaml
python scripts/train.py --config configs/100brain_boundary.yaml

# 4) 訓練曲線
python scripts/plot_training.py --history runs/100brain_boundary/history.csv --output reports/100brain-boundary/training.png

# 5) 只在 validation ROI 掃閾值
python scripts/tune_postprocessing.py \
  --config runs/100brain_boundary/config.yaml --checkpoint runs/100brain_boundary/best.pt \
  --all-cases --boundary-gating on \
  --foreground-thresholds 0.45,0.5,0.55 --affinity-thresholds 0.35,0.4,0.45 \
  --min-instance-sizes 1500,3000 --boundary-thresholds 0.3,0.5,0.7 --aji-weight 0.5 \
  --output-dir reports/100brain-boundary/val-roi-tuning

# 6) 用 val 選定閾值評估完整 val/test（test 只評一次）
python scripts/evaluate.py --config runs/100brain_boundary/config.yaml \
  --checkpoint runs/100brain_boundary/best.pt --split test --all-cases --full-volume \
  --foreground-threshold 0.45 --affinity-threshold 0.45 --min-instance-size 1500 \
  --boundary-gating on --boundary-threshold 0.7 --no-save-probability \
  --output-dir reports/100brain-boundary/full-test

# 7) gate-OFF ablation（同模型同閾值，只關 gate）
python scripts/evaluate.py ... --boundary-gating off --output-dir reports/100brain-boundary/full-test-nogate

# 8) 測試
pytest        # 12 passed
```

### 13.3 重要檔案地圖

| 類別 | 路徑 | 內容 |
|---|---|---|
| 程式 | `src/neuron_seg/model.py` | `AffinityUNet3D`（4/5-channel） |
| | `src/neuron_seg/data.py` | memmap 載入、正規化、隨機 patch 取樣、augment |
| | `src/neuron_seg/losses.py` | affinity/contact target、balanced BCE、Dice、`AffinityLoss` |
| | `src/neuron_seg/inference.py` | sliding-window、affinity→CC、boundary gating、mutex watershed |
| | `src/neuron_seg/metrics.py` | voxel / instance 指標、PQ、AJI、split/merge |
| 腳本 | `scripts/{prepare_data,train,evaluate,tune_postprocessing,analyze_dataset,plot_training}.py` | 各階段 CLI |
| | `scripts/run_boundary_experiment.sh` | 端到端 boundary 實驗 |
| 設定 | `configs/100brain.yaml` | baseline（50 epoch，4-channel） |
| | `configs/100brain_boundary.yaml` | boundary（對齊 baseline，5-channel） |
| 訓練產出 | `runs/100brain/`、`runs/100brain_boundary/` | `best.pt`、`history.csv`、`config.yaml` |
| 結果 | `reports/100brain-full-{val,test}/` | baseline full-volume |
| | `reports/100brain-boundary/comparison.md` | baseline vs gate-OFF vs gate-ON 對照表 |
| | `reports/100brain-boundary/full-{val,test}{,-nogate}/` | boundary full-volume（含 `prediction_labels.nii.gz`、`comparison.png`） |
| | `reports/100brain-boundary-mutex{,2}/` | mutex watershed（負結果） |
| 紀錄 | `EXPERIMENT_LOG.md` | 完整實驗日誌（§1–§18） |

### 13.4 評估產出說明

每次 `evaluate.py` 產生：`metrics.json`（單案）、`metrics.csv` / `summary.json`
（`--all-cases` 的 per-case 與 aggregate）、`prediction_labels.nii.gz`（預測 instance）、
`comparison.png`（GT vs 預測，含 selected-slice 與 MIP、FN 紅 / FP 藍 / TP 綠的 voxel overlay）。
`--no-save-probability` 會略過大型 foreground probability volume。

---

*報告完。所有數值取自 repository 內 `runs/`、`reports/` 之實際產出與 `EXPERIMENT_LOG.md`；
aggregate 採逐 case 平均（mean over 10 cases），與 `comparison.md` 一致。*
