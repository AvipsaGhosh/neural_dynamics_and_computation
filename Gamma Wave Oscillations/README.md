# V1–V2 Gamma Waveform Propagation Simulation inspired by a 2022 paper - Shape analysis of gamma rhythm supports a superlinear inhibitory regime in an inhibition-stabilized network by R. Krishnakumaran, Mohammed Raees, and Supratim Ray

A Python simulation exploring how non-sinusoidal, arch-shaped gamma oscillations in primary visual cortex (V1) propagate downstream to secondary visual cortex (V2).

## Overview

Brain rhythms in the gamma frequency band (30–80 Hz) are often studied for how they might help different brain regions communicate. However, real gamma waves recorded in the visual cortex are rarely smooth sine waves—under strong visual stimulation, they take on a distinct **arch-like shape** caused by harmonics locked at a 180-degree phase relationship.

This project builds a simple computational model in Python to explore two questions:
1. **How are these arch-shaped gamma rhythms generated in V1?**
2. **What happens to that waveform shape when the signal passes downstream into V2?**

## How the Model Works

* **V1 Oscillatory Circuit:** Reproduces a firing-rate neural mass model (the Jadi–Sejnowski framework) of excitatory and inhibitory populations in V1. Under strong input drive, the network naturally produces distorted, arch-shaped gamma rhythms rather than pure sinusoids.
* **Synaptic Transmission to V2:** Connects the V1 output to a downstream V2 population through a standard synaptic low-pass filter, mimicking how cortical neurons integrate incoming spikes over time.
* **Waveform & Spectral Analysis:** Measures how the fundamental gamma frequency and its higher harmonic travel from V1 to V2, showing how synaptic filtering smooths out the sharp arch distortion as the signal propagates.

## Key Takeaways

* **Harmonic Smoothing:** Because cortical synapses act like low-pass filters, higher harmonics attenuate faster than the main gamma rhythm, causing the sharp arch waveform in V1 to appear smoother downstream in V2.
* **Implications for Cortical Communication:** Even without specialized phase-locking mechanisms, simple feedforward drive from V1 naturally produces strong gamma covariation in V2 while reshaping the waveform along the way.

