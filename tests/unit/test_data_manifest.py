import csv

import pytest

from hibso.data.acquisition import MANIFEST_COLUMNS, UNAVAILABLE, write_manifest, read_manifest, normalise_row
from hibso.data.manifest import merge_and_write, check_manifest_contract

EXPECTED = ["dataset_name", "accession", "source_url", "dataset_version", "download_date",
            "source_license", "redistributable", "sample_id", "patient_id", "cohort_id",
            "tissue_type", "cancer_type", "platform", "assay", "sample_type", "gene_count",
            "spot_or_cell_count", "has_histology", "has_coordinates", "has_raw_counts",
            "has_clinical_outcomes", "technical_replicate_group", "local_path", "sha256",
            "preprocessing_status"]


def test_columns_exact():
    assert MANIFEST_COLUMNS == EXPECTED


def test_write_fills_unavailable_and_header(tmp_path):
    p = tmp_path / "m.csv"
    n = write_manifest([{"dataset_name": "A", "sample_id": "s1", "has_histology": True}], p)
    assert n == 1
    with open(p) as fh:
        assert next(csv.reader(fh)) == EXPECTED
    row = read_manifest(p)[0]
    assert row["patient_id"] == UNAVAILABLE and row["has_histology"] == "true"
    assert check_manifest_contract(p) == []


def test_unknown_column_rejected(tmp_path):
    with pytest.raises(ValueError):
        normalise_row({"dataset_name": "A", "bogus": 1})


def test_merge_replaces_only_named_datasets(tmp_path):
    p = tmp_path / "m.csv"
    write_manifest([{"dataset_name": "A", "sample_id": "1"}, {"dataset_name": "B", "sample_id": "2"}], p)
    merge_and_write([{"dataset_name": "A", "sample_id": "3"}], p, replace_datasets=["A"])
    rows = read_manifest(p)
    assert sorted((r["dataset_name"], r["sample_id"]) for r in rows) == [("A", "3"), ("B", "2")]
