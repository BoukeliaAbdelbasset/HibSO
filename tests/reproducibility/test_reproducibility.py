import numpy as np

from hibso.models.dasso import DassoConfig, DassoModel
from hibso.models.observation_models import GaussianObs
from hibso.splines.evaluation import point_matrix


def test_same_config_same_results(mesh):
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 2, (800, 2)); X = X[mesh.locate(X) >= 0]
    y = np.sin(3 * X[:, 0])[:, None]
    B, _ = point_matrix(mesh, X, 2)
    r = [DassoModel(mesh, DassoConfig(lam_bend=1e-5)).fit(GaussianObs(B, y)) for _ in range(2)]
    assert np.array_equal(r[0].C, r[1].C)
