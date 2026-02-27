# =============================================================================
# ASTRA KINETICS - SIMULATION 3: MULTI-MODAL VLA SENSOR FUSION 
# SCENARIO: NAVIGATING A SMOKE-FILLED CORRIDOR
# =============================================================================

!pip install torch

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION ---
torch.manual_seed(42)
np.random.seed(42)

CORRIDOR_LENGTH = 100
TARGET_Y = 5.0 # Center of the corridor

# --- 2. MULTI-MODAL VLA NETWORK ARCHITECTURE ---
# This network takes BOTH visual and RF data, processes them, 
# and fuses them using a simplified attention mechanism.
class MultiModalVLA(nn.Module):
    def __init__(self):
        super().__init__()
        # Visual Pathway (Simulating CNN features)
        self.vis_encoder = nn.Sequential(nn.Linear(2, 16), nn.ReLU())
        # RF Pathway (Simulating Compressed Sensing coefficients)
        self.rf_encoder = nn.Sequential(nn.Linear(2, 16), nn.ReLU())
        
        # Cross-Modal Attention / Fusion Layer
        self.fusion = nn.Sequential(
            nn.Linear(32, 32), nn.ReLU(),
            nn.Linear(32, 1) # Output: Steering angle correction (delta Y)
        )

    def forward(self, vis_data, rf_data):
        vis_feat = self.vis_encoder(vis_data)
        rf_feat = self.rf_encoder(rf_data)
        
        # Concatenate features (Simplified Fusion)
        combined = torch.cat((vis_feat, rf_feat), dim=1)
        steering = self.fusion(combined)
        return steering

# Standard Model (Relies entirely on Vision)
class VisionOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, vis_data, rf_data): # rf_data is ignored
        return self.net(vis_data)

astra_vla = MultiModalVLA()
standard_cnn = VisionOnlyModel()
opt_vla = torch.optim.Adam(astra_vla.parameters(), lr=0.01)
opt_cnn = torch.optim.Adam(standard_cnn.parameters(), lr=0.01)

# --- 3. TRAINING REGIME: LEARNING TO FUSE DATA ---
print("Training Multi-Modal VLA...")
# We train both models in a "Clean" environment where both sensors work perfectly.
epochs = 500
for epoch in range(epochs):
    # Data: [Distance to wall_left, Distance to wall_right]
    # Perfect scenario: both sensors read the same truth
    true_y = (torch.rand(200, 1) * 6) + 2.0 # Range 2 to 8
    
    # Visual and RF sensors both accurately report distance to walls
    vis_sensor = torch.cat((true_y, 10.0 - true_y), dim=1)
    rf_sensor  = torch.cat((true_y, 10.0 - true_y), dim=1)
    
    # Target: Steer back to TARGET_Y (5.0)
    target_steering = TARGET_Y - true_y

    # Train Astra VLA
    opt_vla.zero_grad()
    pred_vla = astra_vla(vis_sensor, rf_sensor)
    loss_vla = nn.MSELoss()(pred_vla, target_steering)
    loss_vla.backward()
    opt_vla.step()

    # Train Standard CNN
    opt_cnn.zero_grad()
    pred_cnn = standard_cnn(vis_sensor, rf_sensor)
    loss_cnn = nn.MSELoss()(pred_cnn, target_steering)
    loss_cnn.backward()
    opt_cnn.step()

print("Training Complete.")

# --- 4. SIMULATION: THE SMOKE-FILLED CORRIDOR ---
# The drone flies down the corridor. At x=40, it enters thick smoke.
# The visual sensor goes blind (returns random noise). 
# The RF sensor (radar/compressed sensing) remains unaffected.

pos_vla = 2.0 # Start off-center
pos_cnn = 2.0

traj_vla = []
traj_cnn = []

for x in range(CORRIDOR_LENGTH):
    # 1. Read Sensors
    true_vis_vla = torch.tensor([[pos_vla, 10.0 - pos_vla]])
    true_rf_vla  = torch.tensor([[pos_vla, 10.0 - pos_vla]])
    
    true_vis_cnn = torch.tensor([[pos_cnn, 10.0 - pos_cnn]])
    true_rf_cnn  = torch.tensor([[pos_cnn, 10.0 - pos_cnn]])

    # THE PERTURBATION: Enter smoke zone (x > 40)
    if x > 40:
        # Vision is completely blinded by smoke (returns massive noise)
        true_vis_vla = torch.randn(1, 2) * 10.0 
        true_vis_cnn = torch.randn(1, 2) * 10.0 

    # 2. Inference
    with torch.no_grad():
        steer_vla = astra_vla(true_vis_vla, true_rf_vla)
        steer_cnn = standard_cnn(true_vis_cnn, true_rf_cnn)

    # 3. Physics Update (Move forward and apply steering)
    # Clamp steering to simulate physical turn limits
    pos_vla += torch.clamp(steer_vla, -0.5, 0.5).item()
    pos_cnn += torch.clamp(steer_cnn, -0.5, 0.5).item()

    traj_vla.append(pos_vla)
    traj_cnn.append(pos_cnn)

# --- 5. ACADEMIC VISUALIZATION ---
plt.style.use('default')
plt.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.4, "grid.linestyle": "--"
})

fig, ax = plt.subplots(figsize=(10, 5))

# Plot Corridor Walls
ax.axhline(0, color='black', linewidth=3)
ax.axhline(10, color='black', linewidth=3)
ax.axhline(TARGET_Y, color='gray', linestyle=':', label='Target Centerline')

# Highlight the Smoke Zone
ax.axvspan(40, 100, color='#64748b', alpha=0.3, label='Visual Obscuration Zone (Smoke)')

# Plot Trajectories
ax.plot(range(CORRIDOR_LENGTH), traj_cnn, color='#B22222', linewidth=2, linestyle='-.', label='Standard CNN (Vision Only)')
ax.plot(range(CORRIDOR_LENGTH), traj_vla, color='#003366', linewidth=2.5, label='Astra VLA (RF-Visual Fusion)')

# Add a "Crash" marker for the CNN
crash_idx = next(i for i, v in enumerate(traj_cnn) if v <= 0 or v >= 10)
if crash_idx:
    ax.plot(crash_idx, traj_cnn[crash_idx], marker='X', color='red', markersize=10, label='Catastrophic Failure')

ax.set_title('Multi-Modal VLA Navigation in Visually Obscured Environments', fontweight='bold', fontsize=14)
ax.set_xlabel('Corridor Distance (m)', fontsize=12)
ax.set_ylabel('Lateral Position (m)', fontsize=12)
ax.set_ylim(-1, 11)
ax.set_xlim(0, 100)
ax.legend(loc='lower left', framealpha=0.9)

plt.savefig('vla_sensor_fusion.png', dpi=300, bbox_inches='tight')
plt.show()