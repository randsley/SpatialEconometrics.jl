"""PySAL side: python run_python.py accuracy|timing <case>   (from .venv)"""
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import spreg
from libpysal.weights import WSP
from mgwr.gwr import GWR

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
mode, case = sys.argv[1:3]
d = np.genfromtxt(HERE / "input" / f"{case}.csv", delimiter=",", names=True)
e = np.genfromtxt(HERE / "input" / f"{case}_W.csv", delimiter=",", skip_header=1)
y = d["y"].reshape(-1, 1)
x = [n for n in d.dtype.names if n.startswith("x")]
X = np.column_stack([d[n] for n in x])
xy = list(zip(d["cx"], d["cy"]))
N = len(y)
W = sp.csr_matrix((e[:, 2], (e[:, 0].astype(int) - 1, e[:, 1].astype(int) - 1)), shape=(N, N))
w = WSP(W).to_W(silence_warnings=True)
assert abs(w.sparse - W).max() < 1e-15, "libpysal changed the weights"
wx = ["W_" + n for n in x]
rows = []


def put(model, cls, names, values):
    for n, v in zip(names, np.asarray(values, float).ravel(), strict=True):
        rows.append((model, cls, n, repr(float(v))))


def fit(model, m, names):
    put(model, "est", names, m.betas)
    put(model, "se", names, np.sqrt(np.diag(m.vm))[: len(names)])
    put(model, "loglik", ["loglik"], [m.logll])
    put(model, "s2", ["s2"], [m.sig2])


def gwr(bw, kernel, fixed):
    return GWR(xy, y, X, bw, kernel=kernel, fixed=fixed).fit()


if mode == "accuracy":
    # Not method="ord": spreg 1.9.2 then builds the information matrix from the
    # symmetrised W, and its standard errors are 2-3% off its own "full" and
    # "LU" ones. The first run of this script used it; see README.md.
    o = dict(method="full" if N <= 1000 else "LU", epsilon=1e-12)
    fit("SAR", spreg.ML_Lag(y, X, w, spat_diag=False, spat_impacts=None, **o), ["const", *x, "rho"])
    fit("SDM", spreg.ML_Lag(y, X, w, slx_lags=1, spat_diag=False, spat_impacts=None, **o),
        ["const", *x, *wx, "rho"])
    fit("SEM", spreg.ML_Error(y, X, w, **o), ["const", *x, "lambda"])
    fit("SDEM", spreg.ML_Error(y, X, w, slx_lags=1, **o), ["const", *x, *wx, "lambda"])
    s = spreg.OLS(y, X, w=w, slx_lags=1)
    put("SLX", "stat", ["const", *x, *wx], s.betas)
    put("SLX", "stat", ["se_" + n for n in ["const", *x, *wx]], np.sqrt(np.diag(s.vm)))
    s = spreg.OLS(y, X, w=w, spat_diag=True)
    put("LM", "stat", ["lag", "error", "robust_lag", "robust_error"],
        [s.lm_lag[0], s.lm_error[0], s.rlm_lag[0], s.rlm_error[0]])
    g = spreg.GM_Error_Het(y, X, w, step1c=True)
    put("SEM-GMM", "gmm_est", ["const", *x, "lambda"], g.betas)
    put("SEM-GMM", "gmm_se", ["const", *x, "lambda"], np.sqrt(np.diag(g.vm)))
    if case == "columbus":
        for name, bw, ker, fixed in (("GWR-gaussian-fixed", 10.0, "gaussian", True),
                                     ("GWR-bisquare-adaptive", 31, "bisquare", False)):
            r = gwr(bw, ker, fixed)
            for k in range(len(x) + 1):
                ids = [f"k{k + 1}_i{i + 1}" for i in range(N)]
                put(name, "gwr_b", ids, r.params[:, k])
                put(name, "gwr_se", ids, r.bse[:, k])
            put(name, "gwr_fit", ["trS", "sigma2", "AICc"], [r.tr_S, r.sigma2, r.aicc])
else:
    lag = dict(method="LU", spat_diag=False, spat_impacts=None)
    fits = {
        "SAR": lambda: spreg.ML_Lag(y, X, w, **lag),
        "SDM": lambda: spreg.ML_Lag(y, X, w, slx_lags=1, **lag),
        "SEM": lambda: spreg.ML_Error(y, X, w, method="LU"),
        "GWR": lambda: gwr(101, "bisquare", False),
    }
    for name, f in fits.items():
        best, reps = float("inf"), 5
        while reps > 0:
            t0 = time.perf_counter()
            f()
            t = time.perf_counter() - t0
            best, reps = min(best, t), (0 if t > 15 else reps - 1)
        put(name, "seconds", ["min"], [best])

(HERE / "results").mkdir(exist_ok=True)
with open(HERE / "results" / f"{mode}_{case}_python.csv", "w", newline="") as fh:
    c = csv.writer(fh)
    c.writerow(["model", "class", "quantity", "value"])
    c.writerows(rows)
