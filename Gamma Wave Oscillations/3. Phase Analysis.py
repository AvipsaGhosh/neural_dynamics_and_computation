# 3. SPECTRAL & HARMONIC PHASE ANALYSIS
# (Exact pipeline from Methods)

def analyze_waveform(lfp_signal, fs):
    # 1. Compute Power Spectral Density (PSD)
    freqs, psd = welch(lfp_signal, fs=fs, nperseg=int(fs))
    
    # Find fundamental gamma peak (30-70 Hz)
    gamma_band = (freqs >= 30) & (freqs <= 70)
    f_gamma = freqs[gamma_band][np.argmax(psd[gamma_band])]
    p_gamma = np.max(psd[gamma_band])
    
    # Find harmonic power near 2 * f_gamma
    harm_band = (freqs >= 2*f_gamma - 5) & (freqs <= 2*f_gamma + 5)
    p_harm = np.max(psd[harm_band])
    harm_ratio = p_harm / p_gamma
    
    # 2. Zero-phase Butterworth bandpass filters (Order 4, 20 Hz passband)
    nyq = 0.5 * fs
    b_g, a_g = butter(4, [(f_gamma - 10)/nyq, (f_gamma + 10)/nyq], btype='band')
    b_h, a_h = butter(4, [(2*f_gamma - 10)/nyq, (2*f_gamma + 10)/nyq], btype='band')
    
    sig_gamma = filtfilt(b_g, a_g, lfp_signal)
    sig_harm = filtfilt(b_h, a_h, lfp_signal)
    
    # 3. Hilbert Transform for instantaneous phase
    phi_gamma = np.angle(hilbert(sig_gamma))
    phi_harm = np.angle(hilbert(sig_harm))
    
    # Equation 1: Phase difference = 2 * phi_gamma - phi_harmonic
    phase_diff = (2 * phi_gamma - phi_harm) % (2 * np.pi)
    
    # Circular mean and Vector Strength
    mean_vector = np.mean(np.exp(1j * phase_diff))
    circ_mean_deg = np.degrees(np.angle(mean_vector)) % 360
    vector_strength = np.abs(mean_vector)
    
    return freqs, psd, f_gamma, harm_ratio, sig_gamma, sig_harm, circ_mean_deg, vector_strength

# Run analysis on V1 and V2 signals
res_v1 = analyze_waveform(lfp_v1, fs)
res_v2_fast = analyze_waveform(lfp_v2_fast, fs)
res_v2_slow = analyze_waveform(lfp_v2_slow, fs)

print(f"V1 Peak Gamma: {res_v1[2]:.1f} Hz | Phase Diff: {res_v1[6]:.1f}° | Vector Strength: {res_v1[7]:.2f} | Harmonic/Gamma Power: {res_v1[3]:.4f}")
print(f"V2 (Fast 2ms):  {res_v2_fast[2]:.1f} Hz | Phase Diff: {res_v2_fast[6]:.1f}° | Vector Strength: {res_v2_fast[7]:.2f} | Harmonic/Gamma Power: {res_v2_fast[3]:.4f}")
print(f"V2 (Slow 12ms): {res_v2_slow[2]:.1f} Hz | Phase Diff: {res_v2_slow[6]:.1f}° | Vector Strength: {res_v2_slow[7]:.2f} | Harmonic/Gamma Power: {res_v2_slow[3]:.4f}")
