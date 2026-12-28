# R side of the GS2SLS and dynamic-panel cases: Rscript run_r_iv_dynamic.R
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
.libPaths(c(file.path(here, ".rlib"), .libPaths()))
suppressPackageStartupMessages({ library(spdep); library(Matrix); library(plm); library(SDPDmod) })
out <- list()
put <- function(model, class, q, v)
  out[[length(out) + 1]] <<- data.frame(model, class, quantity = q, value = sprintf("%.17g", as.numeric(v)))
save <- function(case) {
  write.csv(do.call(rbind, out), file.path(here, "results", paste0("accuracy_", case, "_r.csv")), row.names = FALSE, quote = FALSE)
  out <<- list()
}
weights <- function(name) {
  e <- read.csv(file.path(here, "input", paste0(name, "_W.csv"))); n <- max(e$i); l <- as.character(1:n)
  sparseMatrix(i = e$i, j = e$j, x = e$w, dims = c(n, n), dimnames = list(l, l))
}
rook <- function(W) nb2listw(mat2listw(W, style = "W")$neighbours, style = "W")

# sphet's own SARAR estimators.
d <- read.csv(file.path(here, "input", "iv400.csv")); W <- weights("iv400")
for (h in c(FALSE, TRUE)) {
  g <- sphet::spreg(y ~ x1, d, rook(W), endog = ~ w1, instruments = ~ z1 + z2, lag.instr = TRUE, model = "sarar", het = h)
  b <- g$coefficients; s <- sqrt(diag(as.matrix(g$var))); n <- rownames(as.matrix(b))
  stopifnot(length(b) == 5); print(cbind(b, s))
  names <- c("const", "x1", "w1", "lambda", "rho")   # sphet: lambda is the lag, rho the error
  key <- c("(Intercept)" = "const", x1 = "x1", w1 = "w1", lambda = "rho", rho = "lambda")
  model <- paste0("SARAR-", if (h) "het" else "hom", "-pkg")
  put(model, "pkg_est", key[n], b); put(model, "pkg_se", key[n], s)
}
save("iv400")

d <- read.csv(file.path(here, "input", "dynpanel.csv")); W <- weights("dynpanel")
N <- max(d$unit); T <- nrow(d) / N; g <- c("y_lag", "x1", "x2")
p <- pdata.frame(d, index = c("unit", "period"))
report <- function(name, m, ar) {
  one <- m; one$coefficients <- m$coefficients[[1]]; one$args$model <- "onestep"
  one$residuals <- lapply(m$model, function(x) as.vector(x[, 1] - x[, -1] %*% one$coefficients))
  put(name, "dyn_est", g, m$coefficients[[2]]); put(name, "dyn_se", g, sqrt(diag(vcovHC(m))))
  put(name, "dyn_stat", paste0("one_", g), one$coefficients)
  put(name, "dyn_stat", paste0("one_se_", g), sqrt(diag(vcovHC(one))))
  put(name, "dyn_stat", paste0("naive_se_", g), sqrt(diag(m$vcov)))
  s <- sargan(m, "twosteps"); put(name, "dyn_stat", c("J", "df", "ar1", "ar2"), c(s$statistic, s$parameter, ar))
}
for (cl in c(FALSE, TRUE)) {
  m <- pgmm(y ~ lag(y, 1) + x1 + x2 | lag(y, 2:4), p, effect = "individual", model = "twosteps",
            transformation = "d", collapse = cl)
  report(paste0("GMM-diff", if (cl) "-collapsed"), m,
         sapply(1:2, function(o) mtest(m, order = o, vcov = vcovHC)$statistic))
}

# System GMM. plm gives x separate instruments in the two blocks and starts the
# levels one period earlier, so its own fit is another estimator. Here the
# moments are ours, laid out by unit, and plm's functions do the variances
# and the over-identification test on them.
Y <- matrix(d$y, N, T); X1 <- matrix(d$x1, N, T); X2 <- matrix(d$x2, N, T); ts <- 3:T; q <- length(ts)
for (cl in c(FALSE, TRUE)) {
  Zs <- Ms <- vector("list", N)
  for (i in 1:N) {
    dy <- diff(Y[i, ]); blocks <- lapply(ts, function(t) rev(Y[i, max(1, t - 4):(t - 2)]))
    if (cl) {
      zd <- t(sapply(blocks, function(b) c(b, rep(0, 3 - length(b))))); zl <- matrix(dy[ts - 2], q)
    } else {
      zd <- as.matrix(bdiag(lapply(blocks, function(b) t(b)))); zl <- diag(dy[ts - 2])
    }
    Zs[[i]] <- cbind(as.matrix(bdiag(zd, zl)), rbind(cbind(diff(X1[i, ])[ts - 1], diff(X2[i, ])[ts - 1]), cbind(X1[i, ts], X2[i, ts])))
    Ms[[i]] <- rbind(cbind(dy[ts - 1], dy[ts - 2], diff(X1[i, ])[ts - 1], diff(X2[i, ])[ts - 1]),
                     cbind(Y[i, ts], Y[i, ts - 1], X1[i, ts], X2[i, ts]))
  }
  H <- as.matrix(bdiag(getNamespace("plm")$G(q), diag(q)))
  sum2 <- function(f) Reduce(`+`, Map(f, Zs, Ms))
  ZX <- sum2(function(z, m) crossprod(z, m[, -1])); Zy <- sum2(function(z, m) crossprod(z, m[, 1]))
  A1 <- solve(sum2(function(z, m) t(z) %*% H %*% z)) * N
  B1 <- solve(t(ZX) %*% A1 %*% ZX); b1 <- as.vector(B1 %*% t(ZX) %*% A1 %*% Zy)
  A2 <- solve(sum2(function(z, m) tcrossprod(crossprod(z, m[, 1] - m[, -1] %*% b1))))
  V2 <- solve(t(ZX) %*% A2 %*% ZX); b2 <- as.vector(V2 %*% t(ZX) %*% A2 %*% Zy)
  m <- structure(list(coefficients = list(step1 = b1, step2 = b2), vcov = V2, model = Ms, W = Zs, A1 = A1, A2 = A2, B1 = B1,
                      residuals = lapply(Ms, function(z) as.vector(z[, 1] - z[, -1] %*% b2)),
                      args = list(model = "twosteps", effect = "individual", transformation = "ld", namest = NULL)),
                 class = c("pgmm", "panelmodel"))
  Vc <- vcovHC(m)
  # Arellano & Bond (1991), eq. 8, on the differenced residuals.
  ar <- sapply(1:2, function(o) {
    r <- lapply(m$residuals, function(e) e[1:q]); L <- lapply(r, function(e) c(rep(0, o), e[1:(q - o)]))
    ci <- mapply(function(a, b) sum(a * b), r, L)
    EX <- Reduce(`+`, Map(function(l, z) crossprod(l, z[1:q, -1]), L, Ms))
    Zc <- Reduce(`+`, Map(function(z, e, k) crossprod(z, e) * k, Zs, m$residuals, ci))
    sum(ci) / sqrt(sum(ci^2) - 2 * EX %*% V2 %*% t(ZX) %*% A2 %*% Zc + EX %*% Vc %*% t(EX))
  })
  report(paste0("GMM-sys", if (cl) "-collapsed"), m, ar)
}

# Dynamic spatial panel: SDPDmod's fit, then the definition written out.
s <- c("y_lag", "Wy_lag", "x1", "x2", "rho"); Wd <- as.matrix(W); dimnames(Wd) <- NULL
ev <- eigen(Wd, only.values = TRUE)$values; I <- diag(N); n <- N * (T - 1); Tp <- T - 1
for (fe in c("individual", "twoways")) {
  tag <- if (fe == "individual") "unit" else "twoway"
  a <- list(formula = y ~ x1 + x2, data = d, W = Wd, index = c("unit", "period"), model = "sar", effect = fe,
            dynamic = TRUE, tlaginfo = list(ind = NULL, tl = TRUE, stl = TRUE))
  a[[if (fe == "individual") "LYtrans" else "DIRtrans"]] <- TRUE
  k <- do.call(SDPDm, a); name <- paste0("DSAR-", tag, "-pkg")
  put(name, "qml_raw", s, c(k$coefficients, k$rho)); put(name, "pkg_est", s, c(k$coefficients1, k$rho1))
  put(name, "pkg_se", s, c(k$std1, k$rho.se1))

  dm <- function(m) { m <- m - rowMeans(m); if (fe == "twoways") m <- sweep(m, 2, colMeans(m)); as.vector(m) }
  post <- function(v) matrix(v, N, T)[, -1]; lagt <- function(v) matrix(v, N, T)[, -T]
  y <- dm(post(d$y)); wy <- dm(Wd %*% post(d$y))
  Z <- cbind(dm(lagt(d$y)), dm(Wd %*% lagt(d$y)), dm(post(d$x1)), dm(post(d$x2)))
  e0 <- lm.fit(Z, y); e1 <- lm.fit(Z, wy)
  rss <- function(r) sum((e0$residuals - r * e1$residuals)^2)
  sc <- function(r) -Tp * Re(sum(ev / (1 - r * ev))) + n * sum((e0$residuals - r * e1$residuals) * e1$residuals) / rss(r)
  r <- uniroot(sc, c(-0.9, 0.95), tol = 1e-14)$root; b <- e0$coefficients - r * e1$coefficients; s2 <- rss(r) / n
  Si <- solve(I - r * Wd); G <- Wd %*% Si; lagm <- b[1] * I + b[2] * Wd; A <- Si %*% lagm
  J <- if (fe == "twoways") I - 1 / N else I
  tr <- function(m) sum(J * t(m))                       # tr(J m)
  h <- dm(G %*% matrix(Z %*% b, N)); F <- matrix(0, 6, 6)
  F[1:4, 1:4] <- crossprod(Z) / s2; F[1:4, 5] <- F[5, 1:4] <- crossprod(Z, h) / s2
  F[5, 5] <- sum(h^2) / s2 + Tp * (tr(G %*% J %*% G) + tr(G %*% J %*% t(G)))
  F[5, 6] <- F[6, 5] <- Tp * tr(G) / s2; F[6, 6] <- n / (2 * s2^2)
  # E[score]: T ybar_{-1} has covariance s2 H with vbar, H = sum_k (T-1-k)/T A^k S^-1.
  H <- matrix(0, N, N); Ak <- I
  for (k in 0:(Tp - 2)) { H <- H + (Tp - 1 - k) / Tp * Ak %*% Si; Ak <- Ak %*% A }
  df <- (if (fe == "twoways") N - 1 else N) * (Tp - 1)
  bias <- c(-tr(H), -tr(Wd %*% H), 0, 0, -tr(G %*% lagm %*% H) + (Tp - 1) * tr(G) - Tp * sum(diag(G)), (df - n) / (2 * s2))
  V <- solve(F); th <- c(b, r, s2) - as.vector(V %*% bias); name <- paste0("DSAR-", tag, "-parts")
  res <- y - th[5] * wy - Z %*% th[1:4]
  put(name, "qml_est", s, th[1:5])
  put(name, "qml_se", s, sqrt(diag(V)[1:5] * max(th[6], sum(res^2) / df) / s2))   # our scaling
}
save("dynpanel")
