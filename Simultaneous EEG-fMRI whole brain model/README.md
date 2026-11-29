# 4-ROI Replication: Simultaneous EEG-fMRI Hopf Oscillator Model

A compact 4-ROI prototype replicating the two-stage coupled Hopf oscillator framework from Bandyopadhyay, Chakravarthy, and Roy (*Cerebral Cortex*, 2026) on open resting-state simultaneous EEG-fMRI data.

## Overview
Instead of the full 68-region connectome, this project tests the core mechanics of the paper on a 4-region Default Mode Network subnetwork (Left/Right Isthmus Cingulate and Left/Right Precuneus) using an open simultaneous EEG-fMRI recording (`sub-001`, `run-001`) from OpenNeuro (`ds007216`).

### Pipeline
1. **Data Extraction & Alignment:**
   - **fMRI:** Extracted BOLD time series for the 4 ROIs using Nilearn and interpolated them to 100 Hz ($\Delta t = 0.01\text{ s}$) over a 60-second window.
   - **EEG:** Bandpass-filtered (1.5–49 Hz) and projected onto the same Desikan-Killiany cortical regions using MNE-Python (`sLORETA` on an `oct4` source space), then resampled to 100 Hz.
2. **Stage 1 — Coupled Hopf Oscillators:**
   - Each ROI is modeled by 5 low-frequency oscillators (0.01–0.09 Hz for BOLD) and 5 high-frequency oscillators (1.5–49 Hz for EEG).
   - Oscillators interact via logarithmic power-coupling and update their cross-frequency weights using complex-Hebbian learning.
   - **Key Parameters:** $\Delta t = 0.01\text{ s}$, $\mu = 1.0$, global coupling $G = 1.0$, teacher forcing $\epsilon = 0.15$, frequency/readout learning rates $\beta_\omega = \beta_\alpha = 10^{-4}$, Hebbian time constant $\tau_w = 10^4$, trained for 30 epochs.
3. **Stage 2 — Complex Feedforward Readout:**
   - A PyTorch complex-valued feedforward layer maps the learned oscillator states $Z(t)$ to reconstruct the fast empirical EEG amplitudes.

## Results
- **Stage 1 BOLD Reconstruction:** Mean correlation $r \approx 0.44$ across the 4 ROIs.
- **Stage 2 EEG Reconstruction:** Correlation $r = 0.72\text{--}0.83$ across the 4 ROIs (`0.7219`, `0.7174`, `0.8260`, `0.8289`).

## Known Limitations of This Prototype
- **Short Recording Window:** Running on a 60-second clip (instead of the paper's 194-second window) leaves the Stage 1 linear readout weights ($\alpha$) small, keeping the simulated BOLD amplitude damped relative to the Z-scored empirical curve.
- **Cross-Frequency Weight Saturation:** Over 30 epochs at 100 Hz, the Hebbian time constant ($\tau_w = 10^4$) pushes the cross-frequency coupling amplitudes $|W|$ to their $0.05$ upper clamp across all high-frequency oscillators before strong band-specific separation emerges.
- **Reduced Network Scale:** Scoping to 4 ROIs validates local cross-frequency reconstruction on limited compute, whereas whole-brain graph metrics (FCD, Louvain modularity, and integration/segregation states) require the full 68-ROI parcellation.

## Reference
Bandyopadhyay, A., Chakravarthy, V. S., & Roy, D. (2026). A mechanistic whole brain model to capture simultaneous EEG-fMRI data. *Cerebral Cortex*.
