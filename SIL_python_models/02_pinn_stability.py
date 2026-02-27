# =============================================================================
# ASTRA KINETICS - SIMULATION 2: PINN STABILITY (ACADEMIC FORMAT)
# =============================================================================

!pip install torch

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import time

# --- 1. CONFIGURATION & PHYSICS ---
torch.manual_seed(42)
g, m, dt = 9.81, 1.0, 0.02
# PD Controller constants (Optimal baseline)
kp, kd = 25.0, 10.0

def physics_step(states, thrusts):
    """ Differentiable physics step for batched states: z_next, v_next """
    z = states[:, 0]  # All positions in the batch
    v = states[:, 1]  # All velocities in the batch

    # Ensure thrusts is 1D for element-wise operations if it's (batch_size, 1)
    thrusts_flat = thrusts.squeeze(-1) if thrusts.dim() > 1 else thrusts

    acc = (thrusts_flat / m) - g
    v_next = v + acc * dt
    z_next = z + v_next * dt

    # Stack to form (batch_size, 2) output
    return torch.stack((z_next, v_next), dim=1)

# --- 2. MODELS ---
class VLA_Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

std_net = VLA_Network()
pinn_net = VLA_Network()
opt_std = torch.optim.Adam(std_net.parameters(), lr=0.005)
opt_pinn = torch.optim.Adam(pinn_net.parameters(), lr=0.005)

# --- 3. TRAINING WITH DIFFERENTIABLE PHYSICS ---
# We train both models on a dataset corrupted by sensor noise.
epochs = 800
for epoch in range(epochs):
    # Random training states
    states = torch.rand((256, 2)) * 4 - 2

    # Generate Noisy Expert Target (Simulating bad sensor data)
    z, v = states[:, 0], states[:, 1] # Correctly unpack for batched states
    ideal_thrust = m * g - kp * z - kd * v
    noisy_thrust = ideal_thrust.unsqueeze(1) + torch.randn_like(ideal_thrust.unsqueeze(1)) * 5.0 # High noise, ensure (batch_size, 1)

    # -- Train Standard NN (Data only) --
    opt_std.zero_grad()
    pred_std = std_net(states)
    loss_std = nn.MSELoss()(pred_std, noisy_thrust)
    loss_std.backward()
    opt_std.step()

    # -- Train PINN (Data + Future State Penalty) --
    opt_pinn.zero_grad()
    pred_pinn = pinn_net(states)
    loss_data = nn.MSELoss()(pred_pinn, noisy_thrust)

    # Calculate the physical outcome of the predicted thrust
    next_states = physics_step(states, pred_pinn)
    # Physics Loss: Penalize drifting away from z=0 and v=0
    # Use mean of the squared components of the next_states for physics loss
    loss_phys = torch.mean(next_states**2 + 0.1 * next_states**2)

    # Combined Loss
    loss_pinn = loss_data + 20.0 * loss_phys
    loss_pinn.backward()
    opt_pinn.step()

# --- 4. SIMULATION: DISTURBANCE REJECTION ---
N_steps = 250
# Initial states (as 1x2 tensors to act as a batch of 1)
state_std = torch.tensor([[1.0, 0.0]], dtype=torch.float32) # Start at z=1m, v=0
state_pinn = torch.tensor([[1.0, 0.0]], dtype=torch.float32) # Start at z=1m, v=0

hist_std, hist_pinn = [], []
lat_std, lat_pinn = [],[]

for i in range(N_steps):
    # Standard NN Inference
    t0 = time.perf_counter()
    with torch.no_grad():
        thrust_std = std_net(state_std) # Output will be (1, 1)
    lat_std.append((time.perf_counter() - t0) * 1000)

    # PINN Inference
    t0 = time.perf_counter()
    with torch.no_grad():
        thrust_pinn = pinn_net(state_pinn) # Output will be (1, 1)
    lat_pinn.append((time.perf_counter() - t0) * 1000)

    # Physics Update
    state_std = physics_step(state_std, thrust_std)
    state_pinn = physics_step(state_pinn, thrust_pinn)

    # Disturbance (Wind Gust) at t=2.0s
    if i == 100:
        state_std[0, 1] += 8.0 # Apply to velocity component of the single state
        state_pinn[0, 1] += 8.0 # Apply to velocity component

    hist_std.append(state_std[0, 0].item()) # Append altitude (position component)
    hist_pinn.append(state_pinn[0, 0].item()) # Append altitude

# --- 5. ACADEMIC VISUALIZATION ---
plt.style.use('default')
plt.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "--"
})

time_axis = np.arange(N_steps) * dt

# PLOT 1: Stability
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(time_axis, hist_std, color='#8B0000', linewidth=1.5, label='Standard NN (Data Only)')
ax.plot(time_axis, hist_pinn, color='#003366', linewidth=2, label='PINN (Physics-Informed)')
ax.axhline(0, color='black', linestyle=':', label='Target Altitude ($z=0$)')
ax.axvline(2.0, color='gray', linestyle='--', label='External Perturbation')

ax.set_title('Closed-Loop Stability & Disturbance Rejection', fontweight='bold')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Altitude (m)')
ax.set_ylim(-1.5, 3.5)
ax.legend(loc='upper right')
plt.savefig('pinn_stability.png', dpi=300, bbox_inches='tight')
plt.show()

# PLOT 2: Latency
fig2, ax2 = plt.subplots(figsize=(8, 3))
ax2.plot(time_axis, lat_std, color='#8B0000', alpha=0.6, label=f'Standard NN (Avg: {np.mean(lat_std):.2f}ms)')
ax2.plot(time_axis, lat_pinn, color='#003366', alpha=0.8, label=f'PINN (Avg: {np.mean(lat_pinn):.2f}ms)')
ax2.axhline(15, color='black', linestyle='--', label='15ms Hard Real-Time Limit')
ax2.set_title('Inference Latency Validation', fontweight='bold')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Execution Time (ms)')
ax2.legend()
plt.savefig('latency_comparison.png', dpi=300, bbox_inches='tight')
plt.show()