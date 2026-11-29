# 2. FORWARD EULER SIMULATION (V1 -> V2)

dt = 0.1           # ms (0.0001 s)
fs = 1000.0 / dt   # 10,000 Hz sampling rate
T_total = 2000.0   # ms (2 seconds)
steps = int(T_total / dt)
time = np.arange(steps) * dt

# Arrays for V1 Excitatory (r_E) and Inhibitory (r_I) rates
r_E = np.zeros(steps)
r_I = np.zeros(steps)

# Arrays for Downstream V2 Synaptic Conductances (Fast AMPA vs Slow NMDA/Integrative)
tau_syn_fast = 2.0    # ms
tau_syn_slow = 12.0   # ms
s_fast = np.zeros(steps)
s_slow = np.zeros(steps)

for t in range(steps - 1):
    # V1 JS dynamics
    in_E = W_EE * r_E[t] - W_EI * r_I[t] + I_E
    in_I = W_IE * r_E[t] - W_II * r_I[t] + I_I
    
    dr_E = (-r_E[t] + sigma(in_E, m_E, theta_E)) / tau_E
    dr_I = (-r_I[t] + sigma(in_I, m_I, theta_I)) / tau_I
    
    r_E[t+1] = r_E[t] + dt * dr_E
    r_I[t+1] = r_I[t] + dt * dr_I
    
    # Feedforward synaptic filtering from V1 excitatory output to V2
    s_fast[t+1] = s_fast[t] + dt * ((-s_fast[t] + r_E[t]) / tau_syn_fast)
    s_slow[t+1] = s_slow[t] + dt * ((-s_slow[t] + r_E[t]) / tau_syn_slow)

# Discard initial 1000 ms transient (Analysis window: 1000 to 2000 ms)
mask = time >= 1000.0
t_win = time[mask] / 1000.0  # Convert to seconds

# Construct LFP proxies (Negative sum of population activity, Methods p. 23)
lfp_v1 = -(r_E[mask] + r_I[mask])
lfp_v1 = lfp_v1 - np.mean(lfp_v1)  # Center around 0

# Downstream LFP proxies (negative deflection driven by feedforward synaptic input)
lfp_v2_fast = -s_fast[mask]
lfp_v2_fast = lfp_v2_fast - np.mean(lfp_v2_fast)

lfp_v2_slow = -s_slow[mask]
lfp_v2_slow = lfp_v2_slow - np.mean(lfp_v2_slow)
