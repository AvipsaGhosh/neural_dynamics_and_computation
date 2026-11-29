import numpy as np
import torch
import torch.nn as nn

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

data = np.load('toy_4roi_data.npz')
s1 = np.load('stage1_outputs.npz')

print("Any NaN in D_eeg?", np.isnan(data['D_eeg']).any())
print("Any NaN in Z_hist?", np.isnan(s1['Z_hist']).any())

# If Z_hist overflowed in Stage 1, replace NaNs so we can inspect immediately
Z_clean = np.nan_to_num(s1['Z_hist'].T, nan=0.0, posinf=1.0, neginf=-1.0)
D_eeg = torch.tensor(data['D_eeg'].T, dtype=torch.float32, device=device)
Z_hist = torch.tensor(Z_clean, dtype=torch.cfloat, device=device)

N_ROIS = D_eeg.shape[1]
N_PER_ROI = Z_hist.shape[1] // N_ROIS

def split_scaled_sigmoid(z_complex, a_k=0.5):
    real_part = 2.0 * torch.sigmoid(a_k * z_complex.real) - 1.0
    imag_part = 2.0 * torch.sigmoid(a_k * z_complex.imag) - 1.0
    return torch.complex(real_part, imag_part)

class ComplexEEGReadout(nn.Module):
    def __init__(self, n_osc, n_hidden=20):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(n_osc, n_hidden, dtype=torch.cfloat) * 0.2)
        self.w2 = nn.Parameter(torch.randn(n_hidden, 1, dtype=torch.cfloat) * 0.2)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, z_in):
        h = split_scaled_sigmoid(z_in @ self.w1)
        out = h @ self.w2
        return out.real.squeeze(-1) + self.bias

P_eeg_stage2 = np.zeros_like(data['D_eeg'])

for roi in range(N_ROIS):
    # Use all 40 network oscillators (since ROIs are structurally coupled)
    y_target = D_eeg[:, roi]

    model = ComplexEEGReadout(n_osc=Z_hist.shape[1], n_hidden=20).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    for epoch in range(2500):
        optimizer.zero_grad()
        y_pred = model(Z_hist)
        loss = loss_fn(y_pred, y_target)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        pred_np = model(Z_hist).cpu().numpy()
        pred_std = np.std(pred_np)
        if pred_std > 1e-8:
            pred_np = (pred_np - np.mean(pred_np)) / pred_std
        P_eeg_stage2[roi] = pred_np

    r_s2 = np.corrcoef(data['D_eeg'][roi], P_eeg_stage2[roi])[0, 1]
    print(f"ROI {roi} | Stage-2 EEG Correlation r: {r_s2:.4f}")

np.save('P_eeg_stage2.npy', P_eeg_stage2)
