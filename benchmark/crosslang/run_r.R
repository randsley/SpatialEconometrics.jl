# R side: Rscript run_r.R accuracy|timing <case>   (packages from .rlib)
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
.libPaths(c(file.path(here, ".rlib"), .libPaths()))
suppressPackageStartupMessages({ library(spdep); library(spatialreg); library(Matrix) })
a <- commandArgs(TRUE); mode <- a[1]; case <- a[2]
d <- read.csv(file.path(here, "input", paste0(case, ".csv")))
e <- read.csv(file.path(here, "input", paste0(case, "_W.csv")))
N <- nrow(d); x <- grep("^x", names(d), value = TRUE); K <- length(x)
W <- sparseMatrix(i = e$i, j = e$j, x = e$w, dims = c(N, N),
                  dimnames = list(as.character(1:N), as.character(1:N)))
# nb2listw marks W as similar to a symmetric matrix, which mat2listw does not;
# without the mark spatialreg refuses its sparse Cholesky method.
lw <- nb2listw(mat2listw(W, style = "W")$neighbours, style = "W")
stopifnot(max(abs(as(lw, "CsparseMatrix") - W)) < 1e-15, can.be.simmed(lw))
f <- reformulate(x, "y")
out <- list()
put <- function(model, class, q, v)
  out[[length(out) + 1]] <<- data.frame(model, class, quantity = q, value = sprintf("%.17g", as.numeric(v)))
wx <- paste0("W_", x)

if (mode == "accuracy") {
  ev <- eigenw(lw); ctl <- list(pre_eig = ev, tol.opt = 1e-12)
  fit_out <- function(model, m, names, spat) {
    s <- summary(m)
    put(model, "est", names, coef(m)[grep("^(rho|lambda)$", names(coef(m)), invert = TRUE)])
    put(model, "se", names, m$rest.se)
    for (p in spat) { put(model, "est", p, m[[p]]); put(model, "se", p, m[[paste0(p, ".se")]]) }
    put(model, "loglik", "loglik", m$LL); put(model, "s2", "s2", m$s2)
  }
  sar <- lagsarlm(f, d, lw, control = ctl); fit_out("SAR", sar, c("const", x), "rho")
  sdm <- lagsarlm(f, d, lw, Durbin = TRUE, control = ctl); fit_out("SDM", sdm, c("const", x, wx), "rho")
  fit_out("SEM", errorsarlm(f, d, lw, control = ctl), c("const", x), "lambda")
  if (N <= 1000) {
    fit_out("SDEM", errorsarlm(f, d, lw, Durbin = TRUE, control = ctl), c("const", x, wx), "lambda")
    fit_out("SAC", sacsarlm(f, d, lw, control = list(pre_eig1 = ev, pre_eig2 = ev)),
            c("const", x), c("rho", "lambda"))
    for (p in list(list("SAR", sar), list("SDM", sdm))) {
      i <- impacts(p[[2]], listw = lw)
      put(p[[1]], "effects", paste0("direct_", x), i$direct)
      put(p[[1]], "effects", paste0("indirect_", x), i$indirect)
      put(p[[1]], "effects", paste0("total_", x), i$total)
    }
  }
  s <- summary(lmSLX(f, d, lw))$coefficients
  put("SLX", "stat", c("const", x, wx), s[, 1]); put("SLX", "stat", paste0("se_", c("const", x, wx)), s[, 2])
  mt <- moran.test(d$y, lw, randomisation = TRUE, alternative = "two.sided")
  put("Moran", "stat", c("I", "E", "Var"), mt$estimate); put("Moran", "stat", "z", mt$statistic)
  t <- lm.RStests(lm(f, d), lw, test = c("RSlag", "RSerr", "adjRSlag", "adjRSerr"))
  put("LM", "stat", c("lag", "error", "robust_lag", "robust_error"), sapply(t, function(z) z$statistic))
  g <- sphet::spreg(f, d, lw, model = "error", het = TRUE, step1.c = TRUE)
  put("SEM-GMM", "gmm_est", c("const", x, "lambda"), g$coefficients)
  put("SEM-GMM", "gmm_se", c("const", x, "lambda"), sqrt(diag(as.matrix(g$var))))
}
if (case == "columbus" && mode == "accuracy" || mode == "timing") {
  suppressPackageStartupMessages(library(GWmodel))
  sp <- d; sp::coordinates(sp) <- ~ cx + cy
  gwr <- function(bw, kernel, adaptive) gwr.basic(f, sp, bw = bw, kernel = kernel, adaptive = adaptive)
}
if (mode == "accuracy" && case == "columbus") {
  for (p in list(list("GWR-gaussian-fixed", 10, "gaussian", FALSE),
                 list("GWR-bisquare-adaptive", 31, "bisquare", TRUE))) {
    g <- gwr(p[[2]], p[[3]], p[[4]]); s <- as.data.frame(g$SDF); n <- c("Intercept", x)
    for (k in seq_along(n)) {
      put(p[[1]], "gwr_b", paste0("k", k, "_i", 1:N), s[[n[k]]])
      put(p[[1]], "gwr_se", paste0("k", k, "_i", 1:N), s[[paste0(n[k], "_SE")]])
    }
    put(p[[1]], "gwr_fit", "AICc", g$GW.diagnostic$AICc)
  }
}
if (mode == "timing") {
  # method = "Matrix" (sparse Cholesky) with trace-based standard errors: the
  # route spatialreg documents for large N. The traces are part of the time.
  sar <- function(fun, ...) { tr <- trW(as(lw, "CsparseMatrix"), type = "mult"); fun(f, d, lw, method = "Matrix", trs = tr, ...) }
  fits <- list(SAR = function() sar(lagsarlm), SDM = function() sar(lagsarlm, Durbin = TRUE),
               SEM = function() sar(errorsarlm), GWR = function() gwr(101, "bisquare", TRUE))
  for (n in names(fits)) {
    t <- system.time(fits[[n]]())[["elapsed"]]
    if (t < 15) for (r in 1:4) t <- c(t, system.time(fits[[n]]())[["elapsed"]])
    put(n, "seconds", "min", min(t))
  }
}
dir.create(file.path(here, "results"), showWarnings = FALSE)
write.csv(do.call(rbind, out), file.path(here, "results", paste0(mode, "_", case, "_r.csv")),
          row.names = FALSE, quote = FALSE)
