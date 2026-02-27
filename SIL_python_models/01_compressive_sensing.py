# =============================================================================
# ASTRA KINETICS - SIMULATION 1: COMPRESSIVE SENSING (ACADEMIC FORMAT)
# =============================================================================

!pip install cvxpy

import numpy as np
import matplotlib.pyplot as plt
import scipy.fftpack
import cvxpy as cp
import warnings
warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION ---
np.random.seed(42) # Fix seed for reproducibility in the report
N = 512          # High-dimensional space
M = 128          # Measurements (25% compression)
NOISE_STD = 0.05

# --- 2. GROUND TRUTH GENERATION (Multi-tone RF Signal) ---
t = np.linspace(0, 1, N)
# Create a signal that is sparse in frequency (3 distinct harmonic tones)
x = 2.0 * np.sin(2 * np.pi * 15 * t) + 1.5 * np.sin(2 * np.pi * 40 * t) + 0.5 * np.sin(2 * np.pi * 90 * t)

# --- 3. HARDWARE ACQUISITION ---
Phi = np.random.randn(M, N) / np.sqrt(M) # Normalized Gaussian sensing matrix
y = Phi @ x
y_noisy = y + NOISE_STD * np.random.randn(M)

# --- 4. RECONSTRUCTION (Basis Pursuit) ---
s_hat = cp.Variable(N, complex=True)
Psi_inv = scipy.fftpack.idct(np.eye(N), axis=0, norm='ortho') # Discrete Cosine Transform basis
Theta = Phi @ Psi_inv

objective = cp.Minimize(cp.norm1(s_hat))
epsilon = np.sqrt(M) * NOISE_STD * 1.2
constraint = [cp.pnorm(y_noisy - Theta @ s_hat, p=2) <= epsilon]

problem = cp.Problem(objective, constraint)
problem.solve(solver=cp.SCS, verbose=False)

x_reconstructed = (Psi_inv @ s_hat.value).real
mse = np.mean((x - x_reconstructed)**2)

# --- 5. ACADEMIC VISUALIZATION ---
plt.style.use('default') # White background
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})

fig, axs = plt.subplots(3, 1, figsize=(10, 8), constrained_layout=True)

# Plot 1: Ground Truth
axs[0].plot(t, x, color='#003366', linewidth=1.5, label='Ground Truth ($x$)')
axs[0].set_title('A. Original High-Frequency Signal ($N=512$)', loc='left', fontweight='bold')
axs[0].set_ylabel('Amplitude')
axs[0].legend(loc='upper right')

# Plot 2: Measurements
axs[1].plot(np.arange(M), y_noisy, 'o', color='#8B0000', markersize=3, label='Compressed Measurements ($y$)')
axs[1].set_title(f'B. Sub-Nyquist Acquisition ($M={M}$, 25% Ratio)', loc='left', fontweight='bold')
axs[1].set_ylabel('Measurement Value')
axs[1].legend(loc='upper right')

# Plot 3: Reconstruction
axs[2].plot(t, x, color='#A9A9A9', linewidth=2, linestyle='--', label='Original')
axs[2].plot(t, x_reconstructed, color='#003366', linewidth=1.2, label=f'Reconstructed (MSE: {mse:.2e})')
axs[2].set_title('C. $L_1$ Convex Optimization Recovery', loc='left', fontweight='bold')
axs[2].set_ylabel('Amplitude')
axs[2].set_xlabel('Time (s)')
axs[2].legend(loc='upper right')

plt.savefig('cs_reconstruction.png', dpi=300, bbox_inches='tight')
plt.show()