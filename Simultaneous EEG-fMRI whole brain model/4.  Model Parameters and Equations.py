import numpy as np

# Load preprocessed data
data = np.load('toy_4roi_data.npz')
SC = data['SC']
D_bold = data['D_bold']
D_eeg = data['D_eeg']

N_ROIS, STEPS = D_bold.shape
N_LFO = 5
N_HFO = 5
N_PER_ROI = N_LFO + N_HFO
N_TOTAL = N_ROIS * N_PER_ROI

# Model hyperparameters (Table S1)
DT = 0.01
MU = 1.0
G = 1.0
BETA_W = 1e-4
BETA_ALPHA = 1e-4
TAU_W = 1e4
EPSILON = 0.15  # Gentle teacher forcing prevents Euler cubic overshoot
EPOCHS = 30
W_MIN = 2 * np.pi * 0.005

rng = np.random.default_rng(42)
omega = np.zeros(N_TOTAL)
is_lfo = np.zeros(N_TOTAL, dtype=bool)
roi_idx = np.repeat(np.arange(N_ROIS), N_PER_ROI)

for r in range(N_ROIS):
    base = r * N_PER_ROI
    omega[base : base + N_LFO] = 2 * np.pi * np.geomspace(0.01, 0.09, N_LFO)
    is_lfo[base : base + N_LFO] = True
    omega[base + N_LFO : base + N_PER_ROI] = 2 * np.pi * np.geomspace(1.5, 49.0, N_HFO)

Z = 0.5 * np.exp(1j * rng.uniform(0, 2 * np.pi, N_TOTAL))
alpha = rng.uniform(0.05, 0.15, N_TOTAL)

W = np.zeros((N_TOTAL, N_TOTAL), dtype=complex)
mask_intra = np.zeros((N_TOTAL, N_TOTAL), dtype=bool)
mask_inter_roi = np.zeros((N_TOTAL, N_TOTAL), dtype=bool)
mask_cross_freq = np.zeros((N_TOTAL, N_TOTAL), dtype=bool)
target_inter_amp = np.zeros((N_TOTAL, N_TOTAL))

for i in range(N_TOTAL):
    for j in range(N_TOTAL):
        if i == j:
            continue
        same_roi = (roi_idx[i] == roi_idx[j])
        same_tier = (is_lfo[i] == is_lfo[j])
        init_phase = np.exp(1j * rng.uniform(-np.pi, np.pi))

        if same_roi and same_tier:
            mask_intra[i, j] = True
            W[i, j] = 0.01 * init_phase
        elif (not same_roi) and same_tier:
            sc_val = SC[roi_idx[i], roi_idx[j]]
            if sc_val > 0:
                mask_inter_roi[i, j] = True
                n_tier = N_LFO if is_lfo[i] else N_HFO
                amp = sc_val / (n_tier ** 2)
                target_inter_amp[i, j] = amp
                W[i, j] = amp * init_phase
        elif same_roi and (not same_tier):
            mask_cross_freq[i, j] = True
            W[i, j] = 0.01 * init_phase

for epoch in range(EPOCHS):
    P_bold_hist = np.zeros((N_ROIS, STEPS))
    P_eeg_hist = np.zeros((N_ROIS, STEPS))
    Z_hist = np.zeros((N_TOTAL, STEPS), dtype=complex)

    for step in range(STEPS):
        Z_hist[:, step] = Z
        r = np.abs(Z)
        phi = np.angle(Z)

        e_vec = np.zeros(N_TOTAL)
        for roi in range(N_ROIS):
            base = roi * N_PER_ROI
            lfo_slice = slice(base, base + N_LFO)
            hfo_slice = slice(base + N_LFO, base + N_PER_ROI)

            p_b = np.sum(alpha[lfo_slice] * r[lfo_slice] * np.cos(phi[lfo_slice]))
            p_e = np.sum(alpha[hfo_slice] * r[hfo_slice] * np.cos(phi[hfo_slice]))

            P_bold_hist[roi, step] = p_b
            P_eeg_hist[roi, step] = p_e

            e_vec[lfo_slice] = D_bold[roi, step] - p_b
            e_vec[hfo_slice] = D_eeg[roi, step] - p_e

        omega_log = np.log(np.maximum(omega, W_MIN) / W_MIN) + 1.0
        freq_ratio = omega_log[:, None] / omega_log[None, :]

        Z_pow = (r[None, :] ** freq_ratio) * np.exp(1j * freq_ratio * phi[None, :])
        coupling_input = G * np.sum(W * Z_pow, axis=1)

        dZ = Z * (MU + 1j * omega - r**2) + coupling_input + EPSILON * e_vec
        d_omega = BETA_W * e_vec * np.sin(phi)
        d_alpha = BETA_ALPHA * e_vec * r * np.cos(phi)

        Z_conj_pow = (r[None, :] ** freq_ratio) * np.exp(-1j * freq_ratio * phi[None, :])
        dW = (-W + (Z[:, None] * Z_conj_pow)) / TAU_W

        Z += DT * dZ
        # Prevent Euler cubic instability on sharp EEG transients
        r_new = np.abs(Z)
        overflow = r_new > 2.5
        if np.any(overflow):
            Z[overflow] = 2.5 * Z[overflow] / r_new[overflow]

        omega = np.maximum(omega + DT * d_omega, W_MIN)
        alpha += DT * d_alpha
        W += DT * dW

        phase_W = np.exp(1j * np.angle(W))
        W[mask_intra] = 0.01 * phase_W[mask_intra]
        W[mask_inter_roi] = target_inter_amp[mask_inter_roi] * phase_W[mask_inter_roi]
        W[mask_cross_freq] = np.clip(np.abs(W[mask_cross_freq]), 0.005, 0.05) * phase_W[mask_cross_freq]

    if (epoch + 1) % 5 == 0 or epoch == 0:
        b_r = np.mean([np.corrcoef(D_bold[i], P_bold_hist[i])[0, 1] for i in range(N_ROIS)])
        e_r = np.mean([np.corrcoef(D_eeg[i], P_eeg_hist[i])[0, 1] for i in range(N_ROIS)])
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Mean BOLD r: {b_r:.4f} | Mean Stage-1 EEG r: {e_r:.4f}")

np.savez('stage1_outputs.npz', Z_hist=Z_hist, P_bold=P_bold_hist, P_eeg_stage1=P_eeg_hist, W=W, omega=omega)
