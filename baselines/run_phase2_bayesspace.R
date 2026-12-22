#!/usr/bin/env Rscript
# Official Bioconductor BayesSpace clustering baseline (Visium coords + expression).
# Usage: Rscript run_phase2_bayesspace.R <in_csv> <out_csv> <n_clusters>
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("Need 3 arguments")

lib_local <- file.path(getwd(), ".r_libs")
if (dir.exists(lib_local)) .libPaths(c(lib_local, .libPaths()))

suppressPackageStartupMessages({
  library(BayesSpace)
  library(SingleCellExperiment)
})

df <- read.csv(args[1])
out_csv <- args[2]
q_cl <- as.integer(args[3])

t0 <- proc.time()[["elapsed"]]
expr_cols <- setdiff(colnames(df), c("x", "y", "row", "col"))
pca_mat <- as.matrix(df[, expr_cols, drop = FALSE])
sce <- SingleCellExperiment(
  assays = list(logcounts = t(pca_mat)),
  colData = data.frame(row = as.integer(df$row), col = as.integer(df$col))
)
reducedDim(sce, "PCA") <- pca_mat
set.seed(0)
sce <- spatialCluster(sce, q = q_cl, platform = "Visium", d = ncol(pca_mat),
                      init.method = "mclust", model = "t", nrep = 500, burn.in = 100,
                      gamma = 2, save.chain = FALSE)
rt <- proc.time()[["elapsed"]] - t0
write.csv(data.frame(x = df$x, y = df$y, label = as.integer(colData(sce)$spatial.cluster), runtime_s = rt),
          out_csv, row.names = FALSE)

