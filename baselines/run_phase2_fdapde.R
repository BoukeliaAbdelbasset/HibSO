#!/usr/bin/env Rscript
# Official CRAN fdaPDE smooth.FEM baseline on the exact same hole-preserving mesh.
# Usage: Rscript run_phase2_fdapde.R <nodes.csv> <tris.csv> <train.csv> <test.csv> <out_pred.csv> <out_edge.csv> <edges.csv>
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 7) stop("Need 7 arguments")

lib_local <- file.path(getwd(), ".r_libs")
if (dir.exists(lib_local)) .libPaths(c(lib_local, .libPaths()))

suppressPackageStartupMessages({
  library(fdaPDE)
})

nodes_df <- read.csv(args[1])
tris_df  <- read.csv(args[2])
tr_df    <- read.csv(args[3])
te_df    <- read.csv(args[4])
out_pred <- args[5]
out_edge <- args[6]
edge_df  <- read.csv(args[7])

t0 <- proc.time()[["elapsed"]]
nodes <- as.matrix(nodes_df[, c("x", "y")])
tris  <- as.matrix(tris_df[, c("v1", "v2", "v3")]) # 1-indexed from Python
mesh  <- create.mesh.2D(nodes = nodes, triangles = tris)
basis <- create.FEM.basis(mesh)

X_tr <- as.matrix(tr_df[, c("x", "y")])
X_te <- as.matrix(te_df[, c("x", "y")])
X_ed <- as.matrix(edge_df[, c("x", "y")])
ycols <- setdiff(colnames(tr_df), c("x", "y"))

# Select lambda via GCV on first channel (training set only)
lambdas <- 10^seq(-5, -1, length.out = 7)
y1 <- tr_df[[ycols[1]]]
sol1 <- smooth.FEM(locations = X_tr, observations = y1, FEMbasis = basis, lambda = lambdas, lambda.selection.lossfunction = "GCV")
lam_best <- as.numeric(sol1$solution$lambda)
if (length(lam_best) != 1 || !is.finite(lam_best)) lam_best <- 1e-3

pred_mat <- matrix(NA_real_, nrow = nrow(X_te), ncol = length(ycols))
grad_mag <- rep(0.0, nrow(X_ed))

# Evaluate smoothed FEM gradient magnitude at interior edge midpoints using small finite diff
eps <- max(1e-4, 0.002 * diff(range(nodes[, 1])))
X_epx <- cbind(X_ed[, 1] + eps, X_ed[, 2])
X_emx <- cbind(X_ed[, 1] - eps, X_ed[, 2])
X_epy <- cbind(X_ed[, 1], X_ed[, 2] + eps)
X_emy <- cbind(X_ed[, 1], X_ed[, 2] - eps)

for (j in seq_along(ycols)) {
  yj <- tr_df[[ycols[j]]]
  sj <- smooth.FEM(locations = X_tr, observations = yj, FEMbasis = basis, lambda = lam_best)
  fem <- sj$fit.FEM
  pj <- as.numeric(eval.FEM(fem, locations = X_te))
  pred_mat[, j] <- pj

  px <- as.numeric(eval.FEM(fem, locations = X_epx))
  mx <- as.numeric(eval.FEM(fem, locations = X_emx))
  py <- as.numeric(eval.FEM(fem, locations = X_epy))
  my <- as.numeric(eval.FEM(fem, locations = X_emy))
  gx <- ifelse(is.finite(px) & is.finite(mx), (px - mx) / (2 * eps), 0.0)
  gy <- ifelse(is.finite(py) & is.finite(my), (py - my) / (2 * eps), 0.0)
  grad_mag <- grad_mag + (gx^2 + gy^2)
}
grad_mag <- sqrt(grad_mag / length(ycols))
rt <- proc.time()[["elapsed"]] - t0

colnames(pred_mat) <- ycols
write.csv(data.frame(pred_mat, runtime_s = rt, lambda_best = lam_best), out_pred, row.names = FALSE)
write.csv(data.frame(edge_score = grad_mag, runtime_s = rt, lambda_best = lam_best), out_edge, row.names = FALSE)

