# Log effective rank and log d90 of the spectra estimated with the QuEST function (R package nlshrink, function tau_estimate, default settings)
# for the samples written by write_quest_samples.py.  Output: SAMPLES/quest_estimates.csv
# usage: Rscript quest_inversion.R SAMPLES NLSHRINK_R     (folder of the samples and folder R of the source package nlshrink)
args <- commandArgs(TRUE)
for (f in c("QuEST", "QuEST_grad", "QuEST_wrappers", "linshrink", "tau_estimate")) source(file.path(args[2], paste0(f, ".R")))

quantities <- function(lambda) {
  q <- sort(pmax(lambda, 0), decreasing = TRUE)
  q <- q / sum(q)
  positive <- q[q > 0]
  c(-sum(positive * log(positive)), log(which(cumsum(q) >= 0.9)[1]))
}

index <- read.csv(file.path(args[1], "index.csv"))
rows <- lapply(seq_len(nrow(index)), function(k) {
  r <- index[k, ]
  file <- file.path(args[1], sprintf("x_%02d_%d_%d.bin", r$i, r$n, r$rep))
  X <- matrix(readBin(file, "double", r$n * r$p, 8, endian = "little"), r$n, r$p)
  X <- X[, apply(X, 2, sd) > 0, drop = FALSE]
  invisible(capture.output(tau <- tryCatch(tau_estimate(X / sqrt(mean(X^2))), error = function(e) NULL)))
  v <- if (is.null(tau)) c(NA, NA) else quantities(tau)
  data.frame(i = r$i, n = r$n, rep = r$rep, p = r$p, log_effective_rank = v[1], log_d90 = v[2])
})
write.csv(do.call(rbind, rows), file.path(args[1], "quest_estimates.csv"), row.names = FALSE)
