# Agreement rules for the cross-language comparison, written on 2026-12-28
# BEFORE the first run. A rule that fails stays failed: the cause goes in the
# README, and the tolerance is not moved to meet the result.
#
# Every discrepancy is one number per (case, model, class, tool), the largest
# over the quantities in the class:
#
#   class     discrepancy                                   tolerance
#   est       |ours - theirs| / their standard error        1e-3
#   loglik    |ours - theirs|                               1e-4
#   s2        relative                                      1e-4
#   se        relative, N <= 1000 (both sides exact)        1e-3
#   se        relative, N > 1000 (our traces use 250        2e-2
#             Hutchinson probes)
#   effects   relative (exact impacts against our           1e-4
#             truncated power series)
#   stat      relative; closed forms, no optimiser          1e-8
#   gwr_b     |ours - theirs| / largest |theirs| by         1e-8 fixed bandwidth,
#             column                                        1e-5 adaptive (mgwr
#                                                           widens its by 1e-7)
#   gwr_se    relative                                      as gwr_b
#   gwr_fit   relative; tr(S), sigma2, AICc                 as gwr_b
#   gmm_est   |ours - theirs| / their standard error        1e-2
#   gmm_se    relative                                      1e-2
#
# Mismatches EXPECTED from reading the sources, before running:
#
#   gwr_se    `fit_gwr` reports sigma2*(X'WX)^-1. mgwr reports
#             sigma2*diag(CC'), C = (X'WX)^-1 X'W, the variance of the local
#             estimator. They agree only when the weights are 0 or 1.
#   gmm_se    for beta: ours is the HC3 form, the others use the plain
#             sandwich. For lambda no difference is expected.
#
# Conventions aligned by the scripts, not counted as differences:
#   - our AICc leaves out the constant N*log(2pi); it is added here;
#   - our AdaptiveBandwidth(k) does not count the unit itself, so it is
#     bandwidth k + 1 in GWmodel and mgwr.

# ---------------------------------------------------------------------------
# Panels and gravity, added 2026-12-28 after the rules above had been run and
# before the first run of these two cases. The panel uses est, loglik, s2 and se
# as above, with N = 278 (exact traces).
#
#   glm_est   |ours - theirs| / their standard error        1e-5
#   glm_se    relative, sandwich (HC0)                      1e-5
#   glm_fit   relative; log-likelihood, deviance, alpha     1e-5
#
# Mismatch EXPECTED from reading the source, before running:
#
#   glm_se    for the negative binomial. The NB2 score is
#             x (y - mu) / (1 + alpha*mu); our sandwich's middle matrix
#             uses x (y - mu). If so, it is an error on our side.
#
# Convention aligned by the scripts: spreg's panel error model divides by
# N*T, ours by the N*(T-1) that the unit effects leave, so the PSEM-direct
# standard errors and s2 are rescaled by sqrt((T-1)/T) and (T-1)/T.

function tolerance(class, model, N)
    adaptive = occursin("adaptive", model)
    class == "est"     && return 1e-3
    class == "loglik"  && return 1e-4
    class == "s2"      && return 1e-4
    class == "se"      && return N <= 1000 ? 1e-3 : 2e-2
    class == "effects" && return 1e-4
    class == "stat"    && return 1e-8
    class in ("gwr_b", "gwr_se", "gwr_fit") && return adaptive ? 1e-5 : 1e-8
    class in ("gmm_est", "gmm_se") && return 1e-2
    class in ("glm_est", "glm_se", "glm_fit") && return 1e-5
    error("no rule for class $class")
end
