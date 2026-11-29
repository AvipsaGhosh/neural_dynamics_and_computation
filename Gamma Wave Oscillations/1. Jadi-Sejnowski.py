import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert, welch

# 1. JADI-SEJNOWSKI (JS) MODEL PARAMETERS
# (By taking values from Table 1 of the paper)

W_EE = 16.0
W_IE = 20.0
W_EI = 26.0
W_II = 1.0

tau_E = 20.0   # ms
tau_I = 10.0   # ms

m_E, m_I = 1.0, 1.0
theta_E = 5.0
theta_I = 20.0

# In-regime input drives (Superlinear Inhibitory Regime, Fig 7)
I_E = 7.3
I_I = 9.7

def sigma(x, m, theta):
    """Sigmoidal activation function (Equation 4)"""
    return (1.0 / (1.0 + np.exp(m * (theta - x)))) - (1.0 / (1.0 + np.exp(m * theta)))
