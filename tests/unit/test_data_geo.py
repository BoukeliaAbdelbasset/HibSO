from hibso.data import geo
from hibso.data.acquisition import UNAVAILABLE

BASE = "ftp://ftp.ncbi.nlm.nih.gov/geo/samples/GSM1nnn/{g}/suppl/{g}_{n}"


def _sample(gsm, title, src, p16, rec, py, site, run="Apr_13_24", slide="230913"):
    files = "\n".join(f"!Sample_supplementary_file = {BASE.format(g=gsm, n=n)}" for n in [
        f"{run}_{slide}_cell_feature_matrix.h5", f"{run}_{slide}_cells.parquet.gz",
        f"{run}_{slide}_cell_boundaries.parquet.gz", f"{run}_{slide}_morphology.ome.tif.gz",
        f"{run}_{slide}.tif.gz"])
    return f"""^SAMPLE = {gsm}
!Sample_title = {title}
!Sample_source_name_ch1 = {src}
!Sample_characteristics_ch1 = p16 status: {p16}
!Sample_characteristics_ch1 = recurrence: {rec}
!Sample_characteristics_ch1 = pack years: {py}
!Sample_characteristics_ch1 = site of tumor resection: {site}
{files}
"""


SOFT = "^SERIES = GSE0\n!Series_title = t\n" + "".join([
    _sample("GSM1", "Patient 9, run 1", "HNSCC tumor", "Positive", "Primary", "10", "Oropharynx"),
    _sample("GSM2", "Patient 9, run 2", "HNSCC tumor", "Positive", "Primary", "10", "Oropharynx", run="May_6_24"),
    _sample("GSM3", "Patient 1, run 1", "HNSCC tumor", "Positive", "Recurrent", "50", "Oropharynx"),
    _sample("GSM4", "Patient 10, run 1", "Ameloblastoma", "N/A", "Primary", "NA", "Oral Cavity"),
    _sample("GSM5", "weird title", "HNSCC tumor", "N/A", "Primary", "1", "Larynx"),
])


def test_parse_soft_and_replicates():
    soft = geo.parse_soft(SOFT)
    assert set(soft["samples"]) == {"GSM1", "GSM2", "GSM3", "GSM4", "GSM5"}
    rows = {r["sample_id"]: r for r in geo.derive_sample_table(soft, cohort_id="C")}
    assert rows["GSM1"]["patient_id"] == rows["GSM2"]["patient_id"] == "C_P09"
    assert rows["GSM1"]["technical_replicate_group"] == rows["GSM2"]["technical_replicate_group"]
    assert rows["GSM1"]["n_sections_for_patient"] == 2 and rows["GSM3"]["n_sections_for_patient"] == 1
    assert rows["GSM1"]["xenium_run_date"] == "Apr_13_24" and rows["GSM2"]["xenium_run_date"] == "May_6_24"
    assert rows["GSM4"]["source_name"] == "Ameloblastoma" and rows["GSM4"]["patient_id"] == "C_P10"
    assert rows["GSM5"]["patient_id"] == UNAVAILABLE and "title_not_parseable" in rows["GSM5"]["qc_flags"]
    assert rows["GSM1"]["qc_flags"] == "none"


def test_inconsistent_patient_characteristics_flagged():
    txt = "^SERIES = G\n" + _sample("GSM1", "Patient 2, run 1", "HNSCC tumor", "Positive", "Primary", "5", "Larynx") + \
          _sample("GSM2", "Patient 2, run 2", "HNSCC tumor", "Negative", "Primary", "5", "Larynx")
    rows = geo.derive_sample_table(geo.parse_soft(txt))
    assert all("inconsistent_p16_status_within_patient" in r["qc_flags"] for r in rows)


def test_file_roles():
    c = geo.classify_xenium_file
    assert c("GSM1_Nov_21_24_230322_cell_feature_matrix.h5") == "cell_feature_matrix"
    assert c("GSM1_x_cells.parquet.gz") == "cells"
    assert c("GSM1_x_cell_boundaries.parquet.gz") == "cell_boundaries"
    assert c("GSM1_x_nucleus_boundaries.parquet.gz") == "nucleus_boundaries"
    assert c("GSM1_x_transcripts.parquet.gz") == "transcripts"
    assert c("GSM1_x_morphology.ome.tif.gz") == "morphology_image"
    assert c("GSM1_May_6_24_230913-2.tif.gz") == "he_image"


def test_selection_skips_morphology_and_large_he():
    soft = geo.parse_soft(SOFT)
    files = geo.sample_files(soft)
    sizes = {f["url"]: (10 ** 10 if f["role"] == "morphology_image" else
                        (5 * 10 ** 8 if f["role"] == "he_image" and f["sample_id"] == "GSM3" else 1000))
             for fl in files.values() for f in fl}
    from pathlib import Path
    tasks, dec = geo.select_tasks(files, sizes, "pilot", Path("/r/GSE"), Path("/r"))
    roles = {t.role for t in tasks}
    assert "morphology_image" not in roles and "transcripts" not in roles
    assert not any(t.sample_id == "GSM3" and t.role == "he_image" for t in tasks)   # > H_E_MAX_BYTES
    assert any(t.sample_id == "GSM1" and t.role == "he_image" for t in tasks)
    smoke, d2 = geo.select_tasks(files, sizes, "smoke", Path("/r/GSE"), Path("/r"))
    assert len(d2["selected_samples"]) == 2 and "he_image" not in {t.role for t in smoke}
