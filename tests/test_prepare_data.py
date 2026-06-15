from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.prepare_data import load_case_provenance


def write_case(
    case_dir: Path,
    *,
    run_split: str = "train",
    row_split: str = "train",
    duplicate_identity: bool = False,
) -> None:
    case_dir.mkdir()
    identities = ["Tdc2-F-000001", "Tdc2-F-000002"]
    if duplicate_identity:
        identities[1] = identities[0]
    (case_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "dataset_split": run_split,
                "unique_source_identities": 2,
                "split_manifest_fingerprint": "manifest-123",
                "split_manifest_source_fingerprint": "source-123",
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        {
            "filename": [
                f"{identity}_seg001_warp_volume.am" for identity in identities
            ],
            "neuron_identity": identities,
            "dataset_split": [row_split, row_split],
        }
    ).to_csv(case_dir / "neuron_list.tsv", sep="\t", index=False)


def test_load_case_provenance_accepts_consistent_identity_split(
    tmp_path: Path,
) -> None:
    case_dir = tmp_path / "output_train_N500_K2_R2_s1"
    write_case(case_dir)

    metadata, neurons = load_case_provenance(case_dir)

    assert metadata["dataset_split"] == "train"
    assert list(neurons["neuron_identity"]) == [
        "Tdc2-F-000001",
        "Tdc2-F-000002",
    ]


def test_load_case_provenance_rejects_split_mismatch(tmp_path: Path) -> None:
    case_dir = tmp_path / "output_train_N500_K2_R2_s1"
    write_case(case_dir, row_split="test")

    with pytest.raises(ValueError, match="inconsistent split"):
        load_case_provenance(case_dir)


def test_load_case_provenance_rejects_duplicate_identity(
    tmp_path: Path,
) -> None:
    case_dir = tmp_path / "output_train_N500_K2_R2_s1"
    write_case(case_dir, duplicate_identity=True)

    with pytest.raises(ValueError, match="duplicate source identity"):
        load_case_provenance(case_dir)
