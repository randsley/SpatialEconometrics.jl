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

# ---------------------------------------------------------------------------
# GS2SLS and dynamic panels, added 2026-12-28 after v0.9.3 and before the
# first run of these cases. Two kinds of comparison:
#
#   "-pkg"    the package's own estimator, which differs from ours by
#             definition. Only gross disagreement is a failure.
#   "-parts"  our definition, put together from the package's components
#             (spreg's 2SLS, moments and covariance; plm's Windmeijer
#             variance and tests) or, where there are none, written out in
#             dense matrices.
#
#   pkg_est   |ours - theirs| / our standard error          0.5
#   pkg_se    relative                                      0.25
#   iv_est, iv_se, iv_stat   as above, by parts             1e-4
#   dyn_est, dyn_se, dyn_stat   difference and system GMM   1e-6
#   qml_raw   uncorrected dynamic QML against SDPDmod,      5e-2
#             which searches rho on a grid of 0.001
#   qml_est   corrected, by parts; ours draws 20,000        1e-2
#             probes for the correction, theirs is exact
#   qml_se    by parts                                      1e-2
#
# Definitions that differ, from reading the sources: spreg and sphet
# instrument the filtered model with the unfiltered H, ours with the filtered
# H. SDPDmod sums the correction's series to infinity, ours to T, and adds a
# kurtosis term to the variance.
#
# Mismatches EXPECTED from reading our source, before running. All three
# would be errors on our side:
#
#   dyn_stat  AR(1) and AR(2). Arellano & Bond's cross term has the
#             uncorrected two-step variance; ours has Windmeijer's.
#   qml_est   rho's bias term should be tr(G(gamma + eta W)H). Ours has
#             another (I - rho W)^-1 in it.
#   qml_est   with time effects ours subtracts T*H_1 from the scores of gamma
#             and eta, and its counterpart from rho's. The mean over units
#             of y_{t-1} is uncorrelated with that of v_t, so there should be
#             no such term.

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
    class == "pkg_est" && return 0.5
    class == "pkg_se" && return 0.25
    class in ("iv_est", "iv_se", "iv_stat") && return 1e-4
    class in ("dyn_est", "dyn_se", "dyn_stat") && return 1e-6
    class == "qml_raw" && return 5e-2
    class in ("qml_est", "qml_se") && return 1e-2
    error("no rule for class $class")
end
