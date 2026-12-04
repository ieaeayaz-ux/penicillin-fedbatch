"""
Model settings. Fixed values are starting assumptions: replace any value that
differs from your own model set-up. Only the four parameters in FIT are calibrated.
Units: g, L, h. Oxygen in g O2. DO in mg/L as in the data.
"""

# --- calibrated on Raman-control batches (start value, lower bound, upper bound)
FIT = {
    "mu_max": (0.05, 0.005, 0.5),    # 1/h, maximum specific growth rate
    "qP_max": (0.005, 1e-4, 0.05),   # g P/(g X h), maximum specific production rate
    "Y_XS":   (0.45, 0.05, 1.5),     # g X/g S, biomass yield on sugar
    "Y_XO":   (1.0, 0.05, 5.0),      # g X/g O2, biomass yield on oxygen
}

# --- fixed
FIXED = {
    "K_S":  0.15,     # g/L, Monod constant for sugar (assumption)
    "K_O":  0.5,      # mg/L, Monod constant for dissolved O2 (assumption; DO is never limiting here)
    "K_P":  0.0002,   # g/L, Haldane affinity constant for production (Bajpai & Reuss 1980)
    "K_I":  0.1,      # g/L, Haldane inhibition constant for production (Bajpai & Reuss 1980)
    "Y_PS": 0.9,      # g P/g S, product yield on sugar (assumption)
    "Y_PO": 0.2,      # g P/g O2, product yield on oxygen (assumption)
    "m_S":  0.014,    # g S/(g X h), maintenance on sugar (assumption)
    "m_O":  0.015,    # g O2/(g X h), maintenance on oxygen (assumption)
    "S_f":  600.0,    # g/L, sugar concentration in the feed (assumption, check the IndPenSim set-up)
    "k_h":  None,     # 1/h, penicillin hydrolysis: estimated from the data in step 6
    # oil feed as extra carbon, in glucose-equivalents on an electron (degree of reduction) basis:
    # triolein C57H104O6: 320 e-eq per 885 g; glucose: 24 e-eq per 180 g -> 2.71 g glucose per g oil
    "rho_oil": 920.0,  # g/L, density of the oil feed (assumed pure soybean oil)
    "oil_eq":  0.0,    # g glucose-equivalent per g oil
}

# --- calibration split
CALIB_GROUP = "Raman control"
N_CALIB = 21
SEED = 42

# --- residual scales (each data type is divided by its scale so they weigh equally)
SCALE = {"P": 3.0, "X": 2.0, "OUR": 0.15, "S": 1.0}
WEIGHT = {"P": 1.0, "X": 1.0, "OUR": 1.0, "S": 0.3}
