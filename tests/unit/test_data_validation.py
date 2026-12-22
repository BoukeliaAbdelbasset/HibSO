import gzip
import io

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hibso.data import validation as val


def _write_h5(path, n_genes=5, n_ctrl=2, n_cells=4):
    n_feat = n_genes + n_ctrl
    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        m["shape"] = np.array([n_feat, n_cells])
        m["barcodes"] = np.array([f"c{i}".encode() for i in range(n_cells)])
        m["data"] = np.ones(n_cells, dtype="int32")
        m["indices"] = np.arange(n_cells, dtype="int64") % n_feat
        m["indptr"] = np.arange(n_cells + 1, dtype="int64")
        g = m.create_group("features")
        g["name"] = np.array([f"G{i}".encode() for i in range(n_feat)])
        g["id"] = np.array([f"G{i}".encode() for i in range(n_feat)])
        g["feature_type"] = np.array([b"Gene Expression"] * n_genes + [b"Negative Control Probe"] * n_ctrl)


def _gz_parquet(path, table):
    buf = io.BytesIO()
    pq.write_table(table, buf)
    with gzip.open(path, "wb") as fh:
        fh.write(buf.getvalue())


def test_inspect_h5_counts_genes_not_controls(tmp_path):
    p = tmp_path / "m.h5"
    _write_h5(p)
    r = val.inspect_10x_h5(p)
    assert r["n_gene_features"] == 5 and r["n_features_total"] == 7 and r["n_cells"] == 4
    assert r["integer_counts"] and r["duplicate_gene_names"] == 0


def test_validate_xenium_sample_ok_and_mismatch(tmp_path):
    d = tmp_path / "GSMX"
    d.mkdir()
    _write_h5(d / "GSMX_run_1_cell_feature_matrix.h5")
    ids = [f"c{i}" for i in range(4)]
    _gz_parquet(d / "GSMX_run_1_cells.parquet.gz",
                pa.table({"cell_id": ids, "x_centroid": [0.0] * 4, "y_centroid": [1.0] * 4}))
    _gz_parquet(d / "GSMX_run_1_cell_boundaries.parquet.gz", pa.table({"cell_id": ids * 2}))
    r = val.validate_xenium_sample(d, "GSMX", expected_panel=5)
    assert r["ok"] and r["n_cells"] == r["cells_parquet_rows"] == 4 and r["has_centroids"]
    assert r["cell_boundaries_n_cells"] == 4
    _gz_parquet(d / "GSMX_run_1_cells.parquet.gz", pa.table({"cell_id": ids[:3], "x_centroid": [0.0] * 3,
                                                              "y_centroid": [1.0] * 3}))
    r2 = val.validate_xenium_sample(d, "GSMX", expected_panel=5)
    assert not r2["ok"] and any("cells.parquet rows" in p for p in r2["problems"])
    r3 = val.validate_xenium_sample(d, "GSMX", expected_panel=6)
    assert any("gene features" in w for w in r3["warnings"])
