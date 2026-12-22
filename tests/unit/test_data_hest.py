import pandas as pd

from hibso.data import hest


def test_latest_metadata_csv():
    fs = ["README.md", "HEST_v1_1_0.csv", "HEST_v1_3_0.csv", "HEST_v1_2_1.csv"]
    assert hest.latest_metadata_csv(fs) == "HEST_v1_3_0.csv"
    assert hest.latest_metadata_csv(["README.md"]) is None


def _meta():
    rows = []
    for i in range(8):
        rows.append(dict(id=f"B{i}", species="Homo sapiens", st_technology="Visium", organ="Breast",
                         disease_state="Cancer", oncotree_code="IDC", patient=f"p{i % 3}", spots_under_tissue=1000 + i))
    for i in range(4):
        rows.append(dict(id=f"K{i}", species="Homo sapiens", st_technology="Visium", organ="Kidney",
                         disease_state="Healthy", oncotree_code=None, patient=None, spots_under_tissue=2000 + i))
    rows.append(dict(id="M0", species="Mus musculus", st_technology="Visium", organ="Breast",
                     disease_state="Cancer", oncotree_code="IDC", patient="x", spots_under_tissue=9999))
    rows.append(dict(id="X0", species="Homo sapiens", st_technology="Xenium", organ="Breast",
                     disease_state="Cancer", oncotree_code="IDC", patient="y", spots_under_tissue=9999))
    rows.append(dict(id="H0", species="Homo sapiens", st_technology="Visium HD", organ="Breast",
                     disease_state="Cancer", oncotree_code="IDC", patient="z", spots_under_tissue=9999))
    return pd.DataFrame(rows)


def test_selection_filters_and_prefers_distinct_patients():
    sizes = {f"st/{i}.h5ad": 10 for i in list(_meta()["id"])}
    ids, info = hest.select_pilot_subset(_meta(), sizes, per_cancer_organ=3, per_noncancer_organ=2)
    assert not {"M0", "X0", "H0"} & set(ids)               # mouse / Xenium / HD excluded
    breast = [i for i in ids if i.startswith("B")]
    assert len(breast) == 3
    pats = {_meta().set_index("id").loc[i, "patient"] for i in breast}
    assert len(pats) == 3                                    # distinct patients first
    assert sum(i.startswith("K") for i in ids) == 2
    assert info["why"]["K3"].startswith("noncancer")


def test_selection_respects_byte_budget_and_max():
    sizes = {f"st/{i}.h5ad": 100 for i in list(_meta()["id"])}
    ids, _ = hest.select_pilot_subset(_meta(), sizes, max_total_bytes=250)
    assert len(ids) == 2
    ids, _ = hest.select_pilot_subset(_meta(), sizes, max_samples=3)
    assert len(ids) == 3
