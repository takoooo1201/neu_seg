# Baseline Results

## Dataset

- 10 synthesized brains, each with shape `989 x 646 x 365`.
- 1,476 neuron instances in total; 136-158 per brain.
- Mean foreground occupancy: 0.8008%.
- 784 recorded contacting neuron pairs in total.
- Split by complete volume with seed 42: 8 train, 1 validation, 1 held-out test.

Validation brain:

`output_N500_K138_R141_s1385394996` with 141 neuron instances.

The held-out test brain has not been used for training, threshold selection, or the
reported results.

## Demo Run

The executable demo uses `configs/demo.yaml`:

- 3D residual U-Net with base width 8.
- `64 x 64 x 64` patches.
- 24 training patches and 8 validation patches per epoch.
- 50 epochs, batch size 2, bfloat16 AMP.
- Foreground/contact/uniform sampling probabilities: 0.55/0.30/0.15.

Runtime on NVIDIA GB10:

- Preprocessing all 10 brains: 49 seconds.
- Training 50 epochs: 33 seconds.
- Full validation inference and export: about 60 seconds.

Patch validation at the final epoch:

- Foreground F1: 0.892
- Affinity F1: 0.881

## Full Validation Brain

Postprocessing parameters were selected only on the validation brain:

- Foreground threshold: 0.50
- Affinity threshold: 0.40
- Minimum instance size: 1,500 voxels

Voxel-level results:

| Metric | Value |
|---|---:|
| Accuracy | 0.9975 |
| Precision | 0.9010 |
| Recall | 0.7755 |
| F1 / Dice | 0.8336 |
| IoU | 0.7146 |

Instance-level results:

| Metric | Value |
|---|---:|
| Ground-truth instances | 141 |
| Predicted instances | 160 |
| Precision @ IoU 0.5 | 0.6188 |
| Recall @ IoU 0.5 | 0.7021 |
| F1 @ IoU 0.5 | 0.6578 |
| Mean matched IoU @ 0.5 | 0.7328 |
| Panoptic Quality @ 0.5 | 0.4821 |
| F1 @ IoU 0.75 | 0.3654 |
| Split objects | 25 |
| Merge objects | 11 |

Generated artifacts:

- `reports/demo-training.png`
- `reports/dataset/dataset_overview.png`
- `reports/demo-full-tuned/output_N500_K138_R141_s1385394996/comparison.png`
- `reports/demo-full-tuned/output_N500_K138_R141_s1385394996/metrics.json`
- `reports/demo-full-tuned/output_N500_K138_R141_s1385394996/prediction_labels.nii.gz`
- `reports/demo-full-tuned/output_N500_K138_R141_s1385394996/foreground_probability.nii.gz`

## Interpretation

This is a deliberately small baseline, but it demonstrates the complete workflow:
supervised patch training, contact-aware affinity prediction, full-volume sliding-window
inference, instance reconstruction, NIfTI export, visualization, and object-level
evaluation.

The model already recovers most large neuron structures. Its main errors are broken
thin fibers, split instances, and a smaller number of merges. A larger model trained
with `configs/baseline.yaml`, more patches per epoch, and full-volume validation
threshold tuning should improve these results substantially.

