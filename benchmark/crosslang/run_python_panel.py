"""PySAL side of the panel case: python run_python_panel.py   (from .venv)"""
import csv
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from libpysal.weights import WSP
from spreg.panel_fe import BasePanel_FE_Error, BasePanel_FE_Lag

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
d = np.genfromtxt(HERE / "input" / "panel.csv", delimiter=",", names=True)
e = np.genfromtxt(HERE / "input" / "panel_W.csv", delimiter=",", skip_header=1)
N = int(d["unit"].max())
T = len(d) // N
W = sp.csr_matrix((e[:, 2], (e[:, 0].astype(int) - 1, e[:, 1].astype(int) - 1)), shape=(N, N))
w = WSP(W).to_W(silence_warnings=True)
assert abs(w.sparse - W).max() < 1e-15, "libpysal changed the weights"
y = d["y"].reshape(-1, 1)
X = np.column_stack([d["x1"], d["x2"]])
WX = sp.kron(sp.identity(T), W) @ X
x, wx = ["x1", "x2"], ["W_x1", "W_x2"]
rows = []


def fit(model, m, names, loglik=True):
    se = np.sqrt(np.diag(m.vm))
    for n, b, s in zip(names, np.asarray(m.betas, float).ravel(), se, strict=True):
        rows.extend([(model, "est", n, repr(float(b))), (model, "se", n, repr(float(s)))])
    rows.append((model, "s2", "s2", repr(float(np.squeeze(m.sig2)))))
    if loglik:
        rows.append((model, "loglik", "loglik", repr(float(np.squeeze(m.logll)))))


fit("PSAR-direct", BasePanel_FE_Lag(y, X, w, epsilon=1e-12), [*x, "rho"])
fit("PSDM-direct", BasePanel_FE_Lag(y, np.hstack([X, WX]), w, epsilon=1e-12), [*x, *wx, "rho"])
fit("PSEM-direct", BasePanel_FE_Error(y, X, w, epsilon=1e-12), [*x, "lambda"], loglik=False)
with open(HERE / "results" / "accuracy_panel_python.csv", "w", newline="") as fh:
    c = csv.writer(fh)
    c.writerow(["model", "class", "quantity", "value"])
    c.writerows(rows)
