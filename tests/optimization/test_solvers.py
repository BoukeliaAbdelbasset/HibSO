import numpy as np
import pytest

from hibso.models.dasso import DassoConfig, DassoModel
from hibso.models.observation_models import GaussianObs, NBObs
from hibso.optimization.constrained_qp import graph_laplacian, project_hier, projected_gradient_qp
from hibso.optimization.gate_solver import feasibility_violation, gate_objective, kkt_residual, solve_gates
from hibso.splines.evaluation import point_matrix


def data(mesh, n=1500, seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 2, (n, 2)); X = X[mesh.locate(X) >= 0]
    f = lambda X: np.where(X[:, 0] > 0.8, 1.0, 0.0) + 0.3 * np.sin(2 * X[:, 1])
    return X, f(X) + noise * rng.normal(size=len(X)), f


def test_projection_onto_hierarchy_is_exact():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(2000, 2)) * 1.5
    g0, g1 = project_hier(P[:, 0], P[:, 1])
    assert (g1 >= -1e-12).all() and (g1 <= g0 + 1e-12).all() and (g0 <= 1 + 1e-12).all()
    # optimality: brute-force grid search on a few points
    gx, gy = np.meshgrid(np.linspace(0, 1, 401), np.linspace(0, 1, 401))
    ok = gy <= gx
    for i in range(10):
        d = (gx - P[i, 0]) ** 2 + (gy - P[i, 1]) ** 2
        d[~ok] = np.inf
        assert ((g0[i] - P[i, 0]) ** 2 + (g1[i] - P[i, 1]) ** 2) <= d.min() + 1e-4


@pytest.mark.parametrize("eta", [0.0, 0.5])
def test_gate_qp_feasible_and_kkt(eta):
    rng = np.random.default_rng(1)
    E = 60
    q0, q1 = rng.exponential(2, E), rng.exponential(5, E)
    c0, c1 = rng.uniform(0.5, 2, E), rng.uniform(0.5, 2, E)
    pairs = np.array([[i, i + 1] for i in range(E - 1)])
    L = graph_laplacian(E, pairs, np.ones(E - 1))
    g0, g1, info = solve_gates(q0, c0, q1, c1, eta, L, "hier")
    assert feasibility_violation(g0, g1) < 1e-7
    assert kkt_residual(g0, g1, q0, c0, q1, c1, eta, L) < 1e-5
    # compare against independent projected-gradient solver
    grad = lambda a, b: (2 * (q0 + c0) * a - 2 * c0 + 2 * eta * (L @ a), 2 * (q1 + c1) * b - 2 * c1 + 2 * eta * (L @ b))
    lip = 2 * (np.max(np.r_[q0 + c0, q1 + c1]) + eta * 2 * 2)
    p0, p1, _ = projected_gradient_qp(grad, np.ones(E), np.zeros(E), lip, 200000, 1e-14)
    assert abs(gate_objective(g0, g1, q0, c0, q1, c1, eta, L) - gate_objective(p0, p1, q0, c0, q1, c1, eta, L)) < 1e-6


def test_gate_hierarchy_active_and_slack_cases():
    # slack: derivative cheap to relax? g1* > g0* case violates -> active constraint
    q0, c0 = np.array([10.0]), np.array([1.0])   # g0* = 1/11
    q1, c1 = np.array([0.0]), np.array([1.0])    # g1* = 1 > g0*  -> hierarchy active
    g0, g1, _ = solve_gates(q0, c0, q1, c1, 0.0, None, "hier")
    assert np.isclose(g0[0], g1[0]) and np.isclose(g0[0], 2 / 12)
    q1 = np.array([100.0])                        # g1* small -> slack
    g0, g1, _ = solve_gates(q0, c0, q1, c1, 0.0, None, "hier")
    assert g1[0] < g0[0] and np.isclose(g0[0], 1 / 11)


def test_objective_monotone_and_converged_diagnostics(mesh):
    X, y, f = data(mesh)
    B, _ = point_matrix(mesh, X, 2)
    model = DassoModel(mesh, DassoConfig(lam_bend=1e-5, max_outer=80))
    fit = model.fit(GaussianObs(B, y[:, None]))
    assert fit.diag.status == "converged" and fit.diag.monotone, fit.diag.messages
    assert max(fit.history.linear_residual) < 1e-8
    assert max(fit.history.gate_kkt) < 1e-6 and max(fit.history.gate_violation) < 1e-8
    assert (fit.g0 >= 0).all() and (fit.g1 <= fit.g0 + 1e-10).all() and (fit.g0 <= 1).all()


def test_null_space_handling_and_insufficient_data(mesh):
    # far fewer observations than dofs, no bending, no jump coupling: ridge keeps the system SPD and the solve finite
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (30, 2)); X = X[mesh.locate(X) >= 0]
    B, _ = point_matrix(mesh, X, 2)
    model = DassoModel(mesh, DassoConfig(lam_bend=0.0, gate_mode="none", mu0=0.0, mu1=0.0, ridge=1e-6))
    fit = model.fit(GaussianObs(B, rng.normal(size=(len(X), 1))))
    assert np.all(np.isfinite(fit.C)) and fit.diag.status != "failed"
    w = np.linalg.eigvalsh(fit.final_matrix.toarray()[:200, :200])
    assert w.min() > 0


def test_determinism(mesh):
    X, y, _ = data(mesh)
    B, _ = point_matrix(mesh, X, 2)
    m = DassoModel(mesh, DassoConfig())
    a = m.fit(GaussianObs(B, y[:, None])); b = m.fit(GaussianObs(B, y[:, None]))
    assert np.array_equal(a.C, b.C) and np.array_equal(a.g0, b.g0)


def test_cg_matches_direct(mesh):
    X, y, _ = data(mesh)
    B, _ = point_matrix(mesh, X, 2)
    a = DassoModel(mesh, DassoConfig(solver="direct")).fit(GaussianObs(B, y[:, None]))
    b = DassoModel(mesh, DassoConfig(solver="cg")).fit(GaussianObs(B, y[:, None]))
    pa = B @ a.C; pb = B @ b.C
    assert np.sqrt(np.mean((pa - pb) ** 2)) < 5e-3


def test_adaptive_beats_smooth_on_discontinuity(mesh):
    X, y, f = data(mesh, n=3000)
    B, _ = point_matrix(mesh, X, 2)
    rng = np.random.default_rng(5)
    Xt = rng.uniform(0, 2, (3000, 2)); Xt = Xt[mesh.locate(Xt) >= 0]
    res = {}
    for mode in ("none", "hier"):
        fit = DassoModel(mesh, DassoConfig(gate_mode=mode, lam_bend=1e-5, max_outer=80)).fit(GaussianObs(B, y[:, None]))
        res[mode] = np.sqrt(np.mean((fit.predict(Xt)[0][:, 0] - f(Xt)) ** 2))
    assert res["hier"] < res["none"]


def test_negative_binomial_fit_recovers_rate(mesh):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 2, (2500, 2)); X = X[mesh.locate(X) >= 0]
    lib = rng.uniform(0.5, 2.0, len(X))
    mu = lib * np.exp(0.5 + 0.7 * np.sin(2 * X[:, 0]))
    Y = rng.negative_binomial(5, 5 / (5 + mu))
    B, _ = point_matrix(mesh, X, 2)
    obs = NBObs(B, Y[:, None], np.log(lib), np.array([5.0]))
    fit = DassoModel(mesh, DassoConfig(gate_mode="none", lam_bend=1e-4, max_outer=3, update_dispersion=False)).fit(obs)
    lat, _ = fit.latent(X)
    assert np.sqrt(np.mean((lat[:, 0] - (0.5 + 0.7 * np.sin(2 * X[:, 0]))) ** 2)) < 0.15
    assert fit.diag.monotone
    # Empirical-Bayes dispersion update also recovers the latent rate accurately
    obs2 = NBObs(B, Y[:, None], np.log(lib), np.array([2.0]))
    fit2 = DassoModel(mesh, DassoConfig(gate_mode="none", lam_bend=1e-4, max_outer=3, update_dispersion=True)).fit(obs2)
    lat2, _ = fit2.latent(X)
    assert np.sqrt(np.mean((lat2[:, 0] - (0.5 + 0.7 * np.sin(2 * X[:, 0]))) ** 2)) < 0.15
