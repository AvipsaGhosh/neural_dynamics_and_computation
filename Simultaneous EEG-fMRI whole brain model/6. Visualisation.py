import numpy as np
import matplotlib.pyplot as plt

data = np.load('toy_4roi_data.npz')
s1 = np.load('stage1_outputs.npz')
P_eeg_s2 = np.load('P_eeg_stage2.npy')

D_bold = data['D_bold']
D_eeg = data['D_eeg']
P_bold = s1['P_bold']
W = s1['W']
omega_hz = s1['omega'] / (2 * np.pi)

t = np.arange(D_bold.shape[1]) * 0.01

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

# Panel 1: fMRI BOLD Time-Series Reconstruction (ROI 0)
axes[0].plot(t, D_bold[0], label='Empirical BOLD', color='#1f77b4', linewidth=1.8)
axes[0].plot(t, P_bold[0], label='Simulated BOLD (Stage 1)', color='#ff7f0e', linestyle='--', linewidth=1.8)
r_b = np.corrcoef(D_bold[0], P_bold[0])[0, 1]
axes[0].set_title(f'BOLD Reconstruction (r = {r_b:.2f})')
axes[0].set_xlabel('Time (s)')
axes[0].set_ylabel('Normalized Amplitude')
axes[0].legend()

# Panel 2: EEG Time-Series Reconstruction (First 2 seconds, matching Fig. 2h)
mask_2s = t <= 2.0
axes[1].plot(t[mask_2s], D_eeg[0, mask_2s], label='Empirical EEG', color='#1f77b4', linewidth=1.3)
axes[1].plot(t[mask_2s], P_eeg_s2[0, mask_2s], label='Simulated EEG (Stage 2)', color='#2ca02c', linestyle='--', linewidth=1.3)
r_e = np.corrcoef(D_eeg[0], P_eeg_s2[0])[0, 1]
axes[1].set_title(f'EEG Reconstruction 2s Zoom (r = {r_e:.2f})')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Normalized Amplitude')
axes[1].legend()

# Panel 3: Learned Cross-Frequency Coupling Strength (LFO <-> HFO)
N_ROIS = 4
N_LFO, N_HFO = 5, 5
N_PER_ROI = 10
hfo_freqs = []
hfo_strengths = []

for r in range(N_ROIS):
    base = r * N_PER_ROI
    W_cross = np.abs(W[base : base + N_LFO, base + N_LFO : base + N_PER_ROI])
    mean_strength_per_hfo = W_cross.mean(axis=0)
    hfo_freqs.extend(omega_hz[base + N_LFO : base + N_PER_ROI])
    hfo_strengths.extend(mean_strength_per_hfo)

axes[2].bar(hfo_freqs, hfo_strengths, width=1.8, color='#9467bd', edgecolor='black', alpha=0.85)
axes[2].axvspan(8, 13, color='yellow', alpha=0.2, label='Alpha (8-13 Hz)')
axes[2].axvspan(13, 30, color='green', alpha=0.15, label='Beta (13-30 Hz)')
axes[2].set_title('Learned LFO–HFO Coupling Strength')
axes[2].set_xlabel('HFO Intrinsic Frequency (Hz)')
axes[2].set_ylabel('Mean Hebbian Weight |W|')
axes[2].legend()

plt.tight_layout()
plt.savefig('toy_replication_results.png', dpi=300)
plt.show()
