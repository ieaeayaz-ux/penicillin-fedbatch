"""
Fed-batch penicillin model.

States: biomass X, sugar S, penicillin P (all g/L).
Inputs taken from the data of each batch: sugar feed Fs(t), oil feed Foil(t), volume V(t),
dumped broth Fremoved(t) and dissolved oxygen DO(t).

    mu   = mu_max * S/(K_S+S) * DO/(K_O+DO)                double Monod
    qP   = qP_max * S/(K_P + S + S^2/K_I)                  Haldane
    D    = (dV/dt + Fremoved)/V                            dilution by all inflows
    dX/dt = mu X - D X
    dS/dt = -(mu/Y_XS + qP/Y_PS + m_S) X + (Fs S_f + Foil rho_oil oil_eq)/V - D S
            (S is sugar plus oil, in glucose-equivalents; oil is assumed taken up as fast as it is fed)
    dP/dt = qP X - k_h P - D P
    OUR   = (mu/Y_XO + qP/Y_PO + m_O) X                    compared with measured OUR
"""
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


def col(df, key):
    hits = [c for c in df.columns if key.lower() in c.lower()]
    if not hits:
        raise KeyError(key)
    return hits[0]


class Batch:
    """Data of one batch on a 1-hour grid, plus the input functions."""

    def __init__(self, g, step_h=1.0):
        t = g.columns[0]
        g = g.sort_values(t)
        time = g[t].to_numpy(float)
        self.id = int(g["batch"].iloc[0])
        self.group = g["group"].iloc[0]
        self.cls = g["class"].iloc[0] if "class" in g else None

        def series(key):
            return pd.to_numeric(g[col(g, key)], errors="coerce").to_numpy(float)

        V = pd.Series(series("Vessel Volume")).rolling(5, center=True, min_periods=1).mean().to_numpy()
        dVdt = np.gradient(V, time)
        Frem = np.nan_to_num(series("Dumped broth"))
        D = np.clip((dVdt + Frem) / V, 0, None)

        self._t, self._Fs, self._V, self._D = time, series("Sugar feed rate"), V, D
        self._DO = series("Dissolved oxygen")
        self._Foil = np.nan_to_num(series("Oil flow"))

        self.t = np.arange(time[0], time[-1], step_h)
        self.P = np.interp(self.t, time, series("Penicillin concentration(P:"))
        self.S = np.interp(self.t, time, series("Substrate concentration"))
        self.OUR = np.interp(self.t, time, series("Oxygen Uptake Rate"))
        self.V = np.interp(self.t, time, V)
        xo = series("X_offline")
        ok = ~np.isnan(xo)
        self.tX, self.X = time[ok], xo[ok]
        x0 = self.X[0] if len(self.X) else 0.5
        self.y0 = [x0, max(series("Substrate concentration")[0], 0.0),
                   series("Penicillin concentration(P:")[0]]

    def inputs(self, tt):
        i = min(np.searchsorted(self._t, tt), len(self._t) - 1)
        return self._Fs[i], self._V[i], self._D[i], self._DO[i], self._Foil[i]


def rates(S, DO, p):
    S = max(S, 0.0)
    mu = p["mu_max"] * S / (p["K_S"] + S) * DO / (p["K_O"] + DO)
    qP = p["qP_max"] * S / (p["K_P"] + S + S * S / p["K_I"])
    return mu, qP


def rhs(tt, y, b, p):
    X, S, P = y
    Fs, V, D, DO, Foil = b.inputs(tt)
    mu, qP = rates(S, DO, p)
    dX = mu * X - D * X
    dS = -(mu / p["Y_XS"] + qP / p["Y_PS"] + p["m_S"]) * X + (Fs * p["S_f"] + Foil * p["rho_oil"] * p["oil_eq"]) / V - D * S
    dP = qP * X - p["k_h"] * P - D * P
    return [dX, dS, dP]


def simulate(b, p):
    sol = solve_ivp(rhs, (b.t[0], b.t[-1]), b.y0, t_eval=b.t, args=(b, p),
                    method="LSODA", max_step=1.0, rtol=1e-5, atol=1e-7)
    if not sol.success or sol.y.shape[1] != len(b.t):
        return None
    X, S, P = sol.y
    DO = np.array([b.inputs(tt)[3] for tt in b.t])
    mu, qP = np.vectorize(lambda s, d: rates(s, d, p))(S, DO)
    OUR = (mu / p["Y_XO"] + qP / p["Y_PO"] + p["m_O"]) * X
    return pd.DataFrame({"t": b.t, "X": X, "S": S, "P": P, "OUR": OUR})
