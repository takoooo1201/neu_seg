# 合成腦神經元 3D Instance Segmentation — 專案摘要

## 1. 問題與資料

- **任務**：從合成 FlyCircuit 腦的單通道 3D intensity volume，分割出**每一顆神經元的 instance mask**（instance segmentation，非 semantic）。
- **特性**：神經元會互相**接觸但不重疊**；前景只佔 <1% voxel；主要錯誤與難點是**接觸面的 split / over-segmentation**（一顆神經元被切成多個）。
- **資料**：100 顆 identity-safe 合成腦，於**原始 neuron identity 層級**切分成 80 train / 10 validation / 10 test，確保同一原始神經元不跨 split（無資料洩漏）。每顆 val/test 腦約 90 顆神經元。
- **評估**：以 full-volume 的 **instance-level 指標**為準（F1@IoU0.5/0.75、Panoptic Quality、Aggregated Jaccard Index、split/merge 計數），並在 validation 選 threshold、test 只評一次。

## 2. 方法

**基礎**：patch-based 3D residual U-Net，預測 foreground + affinity，後處理用 threshold + connected components 還原 instance。

**本專案在此之上的貢獻**：

1. **Contact-boundary head**：新增輸出通道預測「接觸面 voxel」。以 **density-balanced BCE + target dilation**（3-voxel band）解決稀疏薄接觸面難以學習的問題。
2. **Contact-weighted affinity loss**：加重「跨不同神經元」的 affinity 邊，讓接觸面切得更乾淨。
3. **Boundary-gated agglomeration**：一條邊只有在「affinity 低 **且** 該處 boundary 高」時才切 → 壓低 split 而不犧牲 merge。
4. **Long-range affinities**：除了 +1 短程，加入 **+3、+9 長程** affinity（多尺度、多任務）。
5. **Capacity scale-up**：base_channels 16 → 48。

## 3. 最終結果（test，held-out，vs baseline）

| 指標 | baseline | **最終模型 (base48)** | Δ |
|---|---:|---:|---:|
| F1 @ IoU 0.5 | 0.778 | **0.798** | +0.020 |
| F1 @ IoU 0.75 | 0.563 | **0.625** | **+0.062** |
| Panoptic Quality @ 0.5 | 0.623 | **0.653** | +0.030 |
| Aggregated Jaccard Index | 0.639 | **0.664** | +0.025 |
| split 數 | 13.4 | **11.6** | −1.8 |
| merge 數 | 7.5 | **6.6** | −0.9 |

- **split 與 merge 同時下降，所有品質指標上升**；進步最大的是**高 IoU 品質（F1@0.75 +0.062）**，代表 instance 邊界明顯更乾淨。
- Validation 一致（F1@0.5 0.841、F1@0.75 0.636、AJI 0.680、split 10.1、merge 5.9），趨勢與 test 相符。

## 4. 探索與消融（什麼有效、什麼無效）

| 嘗試 | 結果 |
|---|---|
| balanced BCE + target dilation | ✅ 救活原本完全學不起來的 boundary head |
| boundary-gated agglomeration | ✅ **首度贏過 baseline** |
| mutex watershed 聚合 | ❌ 負結果：只是把 split 換成 merge，未同時降低 |
| long-range affinities（+9） | ✅ 成為最佳；增益來自**多任務正則化**改善 backbone |
| 較短 offset（+5）/ 密集短程（+2,+3） | ❌ 未勝 +9 |
| boundary head 改 3×3×3 conv | ❌ null（U-Net decoder 已提供足夠 context） |
| capacity scale-up（16→32→48） | ✅ base48 最佳；但增量遞減，base64 不值得 |

## 5. 關鍵洞察

1. **不要只看 patch-level 指標**：boundary head 的 f1@0.5 是誤導性指標（模型輸出接近 0.5，f1 看起來像 0，但相對結構有用）；最終判準是 **full-volume instance metrics + gate ablation**。
2. **Long-range affinity 在稀疏神經上的價值是「多任務正則化」**，不是 mutex watershed 需要的乾淨 repulsion 訊號（後者在密集 EM 影像才成立；本資料 +9 常跨出細神經 → 當 repulsion 偏雜）。
3. **模型越大、affinity 越 sharp，需要更高的 affinity threshold**（0.4 → 0.55）才不會過度連接造成 merge。
4. **容量有明顯 diminishing returns**：F1@0.75 增量 16→32 為 +0.030、32→48 僅 +0.006；32→48 主要是重新平衡 merge/AJI。

## 6. 最終設定與重現

模型 checkpoint：`runs/100brain_scale48/best.pt`（base_channels 48、offsets +1/+3/+9、contact-boundary head、100 epochs）。

```bash
python scripts/evaluate.py \
  --config runs/100brain_scale48/config.yaml \
  --checkpoint runs/100brain_scale48/best.pt \
  --split test --all-cases --full-volume \
  --agglomeration connected --boundary-gating on \
  --foreground-threshold 0.45 --affinity-threshold 0.55 \
  --min-instance-size 1500 --boundary-threshold 0.7
```

## 7. 產出

- 訓練：`runs/100brain_scale48/`（含 config、history、checkpoint）。
- 報告：`reports/100brain-scale48/`（comparison.md、training.png、full val/test 的 `prediction_labels.nii.gz` 與 `comparison.png` 可視化）。
- 完整逐步實驗紀錄與消融：`EXPERIMENT_LOG.md` §14–24。
