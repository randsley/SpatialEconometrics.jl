"""PySAL side of the GS2SLS case: python run_python_iv.py   (from .venv)"""
import csv
import warnings
from pathlib import Path

import numpy as np
import numpy.linalg as la
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
from spreg import error_sp_het as het
from spreg import utils
from spreg.error_sp import BaseGM_Endog_Error
from spreg.twosls import BaseTSLS

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
d = np.genfromtxt(HERE / "input" / "iv400.csv", delimiter=",", names=True)
e = np.genfromtxt(HERE / "input" / "iv400_W.csv", delimiter=",", skip_header=1)
N = len(d)
W = sp.csr_matrix((e[:, 2], (e[:, 0].astype(int) - 1, e[:, 1].astype(int) - 1)), shape=(N, N))
col = lambda *n: np.column_stack([d[k] for k in n])
y, X, Yw, Q = col("y"), np.column_stack([np.ones(N), d["x1"]]), col("w1"), col("z1", "z2")
yend = np.hstack([Yw, W @ y])  # the lag last, as spreg has it
WX = W @ X[:, 1:]  # the lagged constant is the constant
q = np.hstack([WX, W @ WX, Q, W @ Q])
names = ["const", "x1", "w1", "rho", "lambda"]
rows = []


def put(model, cls, qs, vs):
    for n, v in zip(qs, np.asarray(vs, float).ravel(), strict=True):
        rows.append((model, cls, n, repr(float(v))))


# The package's own estimators.
g = BaseGM_Endog_Error(y, X, yend, q, W)
put("SARAR-hom-pkg", "pkg_est", names, g.betas)
put("SARAR-hom-pkg", "pkg_se", names[:-1], np.sqrt(np.diag(g.vm)))
g = het.BaseGM_Combo_Het(y, X, yend, q, W, inv_method="true_inv")
put("SARAR-het-pkg", "pkg_est", names, g.betas)
put("SARAR-het-pkg", "pkg_se", names, np.sqrt(np.diag(g.vm)))

# Our definition from spreg's parts: the filtered model is instrumented by
# the filtered H.
filt = lambda lam, M: M - lam * (W @ M)
first = BaseTSLS(y, X, yend, q=q)
H, Z = first.h, first.z
k = Z.shape[1]


def second(lam):
    return BaseTSLS(filt(lam, y), filt(lam, X), filt(lam, yend), h=filt(lam, H))


def cluster(s2):  # HC0 of the filtered 2SLS times N/(N - 1)
    Zh = s2.h @ (s2.hthi @ (s2.h.T @ s2.z))
    B = la.inv(Zh.T @ s2.z)
    return N / (N - 1) * B @ (Zh.T @ (Zh * s2.u**2)) @ B.T


# Homoskedastic: lambda minimises the two moments e'We/N and
# (e'W'We - tr(W'W)/N e'e)/N, each over e'e/N, at the first-stage residuals.
# (The first run of this script left out the division, which is ours.)
Wd = W.toarray()
A = [Wd, Wd.T @ Wd - np.trace(Wd.T @ Wd) / N * np.eye(N)]
As = [(a + a.T) / 2 for a in A]
mom = lambda lam, u: np.array([(filt(lam, u).T @ a @ filt(lam, u)).item() / N for a in As])
msq = lambda r: np.mean(filt(r, first.u) ** 2)
lam = minimize_scalar(lambda r: np.sum((mom(r, first.u) / msq(r)) ** 2), bounds=(-0.95, 0.95), method="bounded",
                      options={"xatol": 1e-13}).x
s2 = second(lam)
sig2 = (s2.u.T @ s2.u).item() / N
eps = filt(lam, first.u)
se2 = (eps.T @ eps).item() / N
Om = np.array([[2 * se2**2 * np.trace(a @ b) for b in As] for a in As]) / N**2
Zh1 = H @ (first.hthi @ (H.T @ Z))
Bi = la.inv(np.eye(N) - lam * Wd)
C = la.inv(Zh1.T @ Z) @ Zh1.T @ Bi
Gd = np.vstack([-2 * (filt(lam, Z).T @ a @ eps).ravel() / N for a in As])
Om = Om + Gd @ (se2 * C @ C.T) @ Gd.T
J = (mom(lam + 1e-6, first.u) - mom(lam - 1e-6, first.u)) / 2e-6
put("SARAR-hom-parts", "iv_est", names, np.append(s2.betas, lam))
put("SARAR-hom-parts", "iv_se", names,
    np.append(np.sqrt(np.diag(cluster(s2))), np.sqrt(J @ Om @ J) / (J @ J)))
Hu = s2.h.T @ s2.u
put("SARAR-hom-parts", "iv_stat", ["overid", "sigma2"], [(Hu.T @ s2.hthi @ Hu).item() / sig2, sig2])

# Heteroskedastic: spreg's moments, Psi and Omega, with H filtered.
wA1 = utils.get_A1_het(W)


class Reg:  # what spreg's covariance functions read
    pass


tight = lambda m, V=None: refine(m, np.eye(2) if V is None else la.inv(V))


def refine(m, P):  # spreg's optimiser stops at 1e-8 of the objective
    G, gg = m
    ob = lambda r: ((gg - G @ np.array([[r], [r * r]])).T @ P @ (gg - G @ np.array([[r], [r * r]]))).item()
    return minimize_scalar(ob, bounds=(-0.95, 0.95), method="bounded", options={"xatol": 1e-13}).x


l0 = tight(utils._moments2eqs(wA1, W, first.u))
s2 = second(l0)
r = Reg()
r.n, r.h, r.z, r.u = N, s2.h, Z, y - Z @ s2.betas
P = N * s2.hthi @ s2.h.T @ s2.z @ la.inv(s2.z.T @ s2.h @ s2.hthi @ s2.h.T @ s2.z)
m = utils._moments2eqs(wA1, W, r.u)
psi = lambda lam, **o: het.get_vc_het_tsls(W, wA1, r, lam, P, filt(lam, Z), "true_inv", **o)
lam = tight(m, psi(tight(m)))
V = het.get_Omega_GS2SLS(W, lam, r, m[0], psi(lam, save_a1a2=True), P)
se = np.sqrt(np.diag(V))
# get_Omega's block for the coefficients takes the residuals filtered at the
# final lambda; ours are those of step 2, filtered at the first.
se[:k] = np.sqrt(np.diag(cluster(s2)))
put("SARAR-het-parts", "iv_est", names, np.append(s2.betas, lam))
put("SARAR-het-parts", "iv_se", names, se)
S = la.inv(s2.h.T @ (s2.h * s2.u**2))
hz, hy = s2.h.T @ s2.z, s2.h.T @ s2.y
res = hy - hz @ la.solve(hz.T @ S @ hz, hz.T @ S @ hy)
put("SARAR-het-parts", "iv_stat", ["overid", "sigma2"], [(res.T @ S @ res).item(), (s2.u.T @ s2.u).item() / N])

with open(HERE / "results" / "accuracy_iv400_python.csv", "w", newline="") as fh:
    c = csv.writer(fh)
    c.writerow(["model", "class", "quantity", "value"])
    c.writerows(rows)
