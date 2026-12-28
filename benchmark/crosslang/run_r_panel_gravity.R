# R side of the panel and gravity cases: Rscript run_r_panel_gravity.R
#
# Panel. Lee & Yu's (2010) transformation for unit effects turns the panel into
# T-1 cross-sections, which spatialreg fits as one, with block-diagonal weights.
# With time effects as well, the transformed weights are dense and may be
# negative, which spatialreg refuses, so that likelihood is written out here.
# Gravity. glm with one dummy per origin and destination, MASS for the negative
# binomial, and the sandwich from the full design.
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
.libPaths(c(file.path(here, ".rlib"), .libPaths()))
suppressPackageStartupMessages({ library(spdep); library(spatialreg); library(Matrix); library(MASS) })
out <- list()
put <- function(model, class, q, v)
  out[[length(out) + 1]] <<- data.frame(model, class, quantity = q, value = sprintf("%.17g", as.numeric(v)))
save <- function(case) {
  write.csv(do.call(rbind, out), file.path(here, "results", paste0("accuracy_", case, "_r.csv")), row.names = FALSE, quote = FALSE)
  out <<- list()
}

d <- read.csv(file.path(here, "input", "panel.csv")); e <- read.csv(file.path(here, "input", "panel_W.csv"))
N <- max(d$unit); T <- nrow(d) / N; x <- c("x1", "x2"); wx <- paste0("W_", x)
W <- sparseMatrix(i = e$i, j = e$j, x = e$w, dims = c(N, N))
# Orthonormal columns orthogonal to the constant: Q'Q = I, QQ' = I - 11'/n.
basis <- function(n) { h <- contr.helmert(n); sweep(h, 2, sqrt(colSums(h^2)), "/") }
sweep_t <- function(v) as.vector(matrix(v, N, T) %*% basis(T))
u <- data.frame(y = sweep_t(d$y), x1 = sweep_t(d$x1), x2 = sweep_t(d$x2))
B <- kronecker(Diagonal(T - 1), W); dimnames(B) <- rep(list(as.character(seq_len(nrow(B)))), 2)
lw <- nb2listw(mat2listw(as(B, "CsparseMatrix"), style = "W")$neighbours, style = "W")
stopifnot(max(abs(as(lw, "CsparseMatrix") - B)) < 1e-15)
one <- mat2listw(as(`dimnames<-`(W, rep(list(as.character(1:N)), 2)), "CsparseMatrix"), style = "W")
ctl <- list(pre_eig = rep(eigenw(nb2listw(one$neighbours, style = "W")), T - 1), tol.opt = 1e-12)
fit_out <- function(model, m, names, p) {
  put(model, "est", names, coef(m)[names(coef(m)) != p]); put(model, "se", names, m$rest.se)
  put(model, "est", p, m[[p]]); put(model, "se", p, m[[paste0(p, ".se")]])
  put(model, "loglik", "loglik", m$LL); put(model, "s2", "s2", m$s2)
}
f <- y ~ 0 + x1 + x2
fit_out("PSAR-LY-unit", lagsarlm(f, u, lw, control = ctl), x, "rho")
fit_out("PSDM-LY-unit", lagsarlm(f, u, lw, Durbin = TRUE, control = ctl), c(x, wx), "rho")
fit_out("PSEM-LY-unit", errorsarlm(f, u, lw, control = ctl), x, "lambda")

# Both effects: also project each cross-section on the N-1 directions
# orthogonal to the constant, where the weights become Q'WQ.
Q <- basis(N); S <- as.matrix(crossprod(Q, as.matrix(W %*% Q))); n <- (N - 1) * (T - 1)
both <- function(v) as.vector(crossprod(Q, matrix(v, N, T - 1)))
lag <- function(v) as.vector(S %*% matrix(v, N - 1))
ev <- eigen(S, only.values = TRUE)$values
y <- both(u$y); X <- cbind(both(u$x1), both(u$x2)); WXd <- cbind(lag(X[, 1]), lag(X[, 2]))
# W applied before the transform and after it agree, W being row-standardised.
stopifnot(max(abs(both(as.vector(B %*% u$x1)) - WXd[, 1])) < 1e-10)
ml <- function(model, X, names, p) {
  ols <- function(r) if (p == "rho") lm.fit(X, y - r * lag(y)) else lm.fit(X - r * apply(X, 2, lag), y - r * lag(y))
  ll <- function(r) (T - 1) * sum(log(Mod(1 - r * ev))) - n / 2 * (log(2 * pi) + 1 + log(sum(ols(r)$residuals^2) / n))
  r <- optimize(ll, c(-0.99, 0.99), maximum = TRUE, tol = 1e-12)$maximum
  g <- function(r) (ll(r + 1e-5) - ll(r - 1e-5)) / 2e-5
  r <- uniroot(g, r + c(-1e-3, 1e-3), tol = 1e-13)$root
  m <- ols(r); b <- m$coefficients; s2 <- sum(m$residuals^2) / n; k <- length(b)
  G <- S %*% solve(diag(N - 1) - r * S); I <- matrix(0, k + 2, k + 2)
  Z <- if (p == "rho") X else X - r * apply(X, 2, lag)
  I[1:k, 1:k] <- crossprod(Z) / s2
  I[k + 1, k + 1] <- (T - 1) * (sum(diag(G %*% G)) + sum(G^2))
  if (p == "rho") {
    h <- as.vector(G %*% matrix(X %*% b, N - 1)); I[1:k, k + 1] <- I[k + 1, 1:k] <- crossprod(X, h) / s2
    I[k + 1, k + 1] <- I[k + 1, k + 1] + sum(h^2) / s2
  }
  I[k + 1, k + 2] <- I[k + 2, k + 1] <- (T - 1) * sum(diag(G)) / s2; I[k + 2, k + 2] <- n / (2 * s2^2)
  put(model, "est", c(names, p), c(b, r)); put(model, "se", c(names, p), sqrt(diag(solve(I)))[1:(k + 1)])
  put(model, "loglik", "loglik", ll(r)); put(model, "s2", "s2", s2)
}
ml("PSAR-LY-twoway", X, x, "rho"); ml("PSDM-LY-twoway", cbind(X, WXd), c(x, wx), "rho"); ml("PSEM-LY-twoway", X, x, "lambda")
save("panel")

d <- read.csv(file.path(here, "input", "gravity.csv")); d$o <- factor(d$o); d$d <- factor(d$d)
ctl <- glm.control(epsilon = 1e-14, maxit = 200)
sandwich <- function(m) {
  Z <- model.matrix(m); B <- solve(crossprod(Z * sqrt(m$weights)))
  V <- B %*% crossprod(Z * (m$weights * m$residuals)) %*% B; sqrt(diag(V))[x]
}
for (fe in list(list("both", y ~ x1 + x2 + o + d), list("origin", y ~ x1 + x2 + o), list("dest", y ~ x1 + x2 + d))) {
  m <- glm(fe[[2]], poisson, d, control = ctl); name <- paste0("PPML-", fe[[1]])
  put(name, "glm_est", x, coef(m)[x]); put(name, "glm_se", x, sandwich(m))
  put(name, "glm_fit", c("loglik", "deviance"), c(logLik(m), deviance(m)))
  th <- 0
  for (i in 1:200) {
    new <- theta.mm(d$y, fitted(m), m$df.residual, limit = 200, eps = 1e-13)
    if (abs(new / th - 1) < 1e-12) break
    th <- new; m <- glm(fe[[2]], negative.binomial(th), d, control = ctl)
  }
  stopifnot(i < 200); name <- paste0("NB-", fe[[1]])
  put(name, "glm_est", x, coef(m)[x]); put(name, "glm_se", x, sandwich(m))
  put(name, "glm_fit", c("loglik", "deviance", "alpha"),
      c(sum(dnbinom(d$y, size = th, mu = fitted(m), log = TRUE)), deviance(m), 1 / th))
}
save("gravity")
