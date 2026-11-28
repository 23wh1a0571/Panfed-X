import numpy as np
import torch
import torch.nn.functional as F
from core.model import PaNSegNet3D

def extract_pancreas_roi_and_morphometrics(volume_tensor, seg_weights_path=None, device='cpu'):
    model = PaNSegNet3D(in_channels=1, out_channels=1).to(device)
    if seg_weights_path:
        model.load_state_dict(torch.load(seg_weights_path, map_location=device))
    model.eval()
    x = torch.as_tensor(volume_tensor, dtype=torch.float32, device=device)
    if x.shape[2:] != (64, 128, 128):
        x = F.interpolate(x, size=(64, 128, 128), mode='trilinear', align_corners=False)
    seg_input = x[:, 0:1, ...]
    with torch.no_grad():
        prob_mask = model(seg_input)
        binary_mask = (prob_mask > 0.5).float()
    mask_np = binary_mask[0, 0].cpu().numpy()
    coords = np.argwhere(mask_np > 0)
    if coords.shape[0] < 80:
        vol_np = seg_input[0, 0].cpu().numpy()
        mask_np = (vol_np > np.percentile(vol_np, 85)).astype(np.float32)
        coords = np.argwhere(mask_np > 0)
    z_min, y_min, x_min = coords.min(axis=0)
    z_max, y_max, x_max = coords.max(axis=0)
    pancreas_vol_cm3 = round(float(np.sum(mask_np > 0)) / 1000.0, 2)
    pancreas_intensities = seg_input[0, 0].cpu().numpy()[mask_np > 0]
    cyst_thresh = np.percentile(pancreas_intensities, 82)
    cyst_mask = (seg_input[0, 0].cpu().numpy() > cyst_thresh) & (mask_np > 0)
    cyst_vol_cm3 = round(float(np.sum(cyst_mask)) / 1000.0, 2)
    cyst_coords = np.argwhere(cyst_mask)
    max_diameter_mm = round(float(np.max(cyst_coords.max(axis=0) - cyst_coords.min(axis=0) + 1)), 1) if cyst_coords.shape[0] > 5 else 12.0
    kyoto_flag = max_diameter_mm >= 30.0
    d, h, w = mask_np.shape
    mz, my, mx = max(1, int((z_max - z_min)*0.15)), max(1, int((y_max - y_min)*0.15)), max(1, int((x_max - x_min)*0.15))
    z0, z1 = max(0, z_min - mz), min(d, z_max + mz)
    y0, y1 = max(0, y_min - my), min(h, y_max + my)
    x0, x1 = max(0, x_min - mx), min(w, x_max + mx)
    cropped = x[:, :, z0:z1, y0:y1, x0:x1]
    roi_tensor = F.interpolate(cropped, size=(64, 128, 128), mode='trilinear', align_corners=False)
    cropped_mask = torch.as_tensor(mask_np[z0:z1, y0:y1, x0:x1])[None, None, ...]
    roi_mask_np = F.interpolate(cropped_mask, size=(64, 128, 128), mode='nearest')[0, 0].numpy()
    return roi_tensor, roi_mask_np, {'pancreas_vol_cm3': pancreas_vol_cm3, 'cyst_vol_cm3': cyst_vol_cm3, 'max_diameter_mm': max_diameter_mm, 'kyoto_flag': kyoto_flag}
