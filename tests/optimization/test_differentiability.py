import numpy as np
import torch

from hibso.models.dasso import DassoConfig, DassoModel
from hibso.models.observation_models import GaussianObs
from hibso.optimization.implicit_diff import DifferentiableDasso
from hibso.splines.evaluation import point_matrix


def setup(mesh, n=800, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 2, (n, 2)); X = X[mesh.locate(X) >= 0]
    f = lambda X: np.where(X[:, 0] > 0.8, 1.0, 0.0)
    y = f(X) + 0.05 * rng.normal(size=len(X))
    Xt = rng.uniform(0, 2, (300, 2)); Xt = Xt[mesh.locate(Xt) >= 0]
    B, _ = point_matrix(mesh, X, 2); Bt, _ = point_matrix(mesh, Xt, 2)
    return B, y, Bt, f(Xt)


def test_implicit_gradient_matches_finite_differences(mesh):
    B, y, Bt, yt = setup(mesh)
    model = DassoModel(mesh, DassoConfig(lam_bend=1e-5))
    dd = DifferentiableDasso(model, GaussianObs(B, y[:, None]), rounds=2)
    E = model.ops.n_edges
    Btt, ytt = torch.from_numpy(Bt.toarray()), torch.from_numpy(yt)
    k1 = torch.full((E,), 0.3, dtype=torch.float64)

    def loss(k0):
        C, _, _ = dd.forward(k0, k1)
        return ((Btt @ C[:, 0] - ytt) ** 2).mean()

    k0 = torch.full((E,), 0.3, dtype=torch.float64, requires_grad=True)
    L = loss(k0); L.backward(); g = k0.grad.clone()
    for seed in range(3):
        v = torch.randn(E, generator=torch.Generator().manual_seed(seed), dtype=torch.float64); v /= v.norm()
        eps = 1e-3  # avoids cancellation noise from sparse linear-solve residual (~1e-10)
        with torch.no_grad():
            fd = (loss(k0 + eps * v) - loss(k0 - eps * v)) / (2 * eps)
        assert abs((g @ v).item() - fd.item()) < 5e-3 * max(abs(fd.item()), 1e-6) + 1e-8


def test_gradient_finite_and_stable_under_small_perturbation(mesh):
    B, y, Bt, yt = setup(mesh)
    model = DassoModel(mesh, DassoConfig(lam_bend=1e-5))
    dd = DifferentiableDasso(model, GaussianObs(B, y[:, None]), rounds=2)
    E = model.ops.n_edges
    k = torch.full((E,), 0.3, dtype=torch.float64, requires_grad=True)
    Btt, ytt = torch.from_numpy(Bt.toarray()), torch.from_numpy(yt)
    grads = []
    for jitter in (0.0, 1e-8):
        k.grad = None
        C, _, _ = dd.forward(k + jitter, k.detach() * 0 + 0.3)
        ((Btt @ C[:, 0] - ytt) ** 2).mean().backward()
        grads.append(k.grad.clone())
    assert torch.isfinite(grads[0]).all()
    assert (grads[0] - grads[1]).norm() <= 1e-4 * grads[0].norm() + 1e-12


def test_unrolled_forward_agrees_with_numpy_alternation_after_rounds(mesh):
    # the unrolled map starts from the free fit and applies exactly the same closed-form gate/coef updates
    B, y, *_ = setup(mesh)
    cfg = DassoConfig(lam_bend=1e-5, max_outer=3)
    model = DassoModel(mesh, cfg)
    obs = GaussianObs(B, y[:, None])
    dd = DifferentiableDasso(model, obs, rounds=2)
    E = model.ops.n_edges
    C, g0, g1 = dd.forward(torch.full((E,), cfg.kappa0, dtype=torch.float64), torch.full((E,), cfg.kappa1, dtype=torch.float64))
    fit = model.fit(obs)  # init gates 0: outer it1 = free fit -> gates; it2 = C(g) -> gates; it3 ...
    # rounds=2 executes C0(free) -> g1 -> C1 -> g2 -> C2 (3 coefficient solves), matching max_outer=3
    fit3 = DassoModel(mesh, DassoConfig(lam_bend=1e-5, max_outer=3), ops=model.ops).fit(obs)
    assert np.allclose(fit3.C, C.numpy(), atol=1e-7)
