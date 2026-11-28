import numpy as np
import nibabel as nib
from scipy.ndimage import zoom


def process_single_nifti(file_path, target_shape=(64, 128, 128)):
    img = nib.load(file_path)
    orig_axcodes = "".join(nib.aff2axcodes(img.affine))
    img = nib.as_closest_canonical(img)  # Enforce RAS+ orientation

    zooms = [float(z) if z > 0 else 1.0 for z in img.header.get_zooms()[:3]]
    data = img.get_fdata(dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    data = np.transpose(data, (2, 1, 0))

    orig_shape = data.shape
    scale_factors = [t / s for t, s in zip(target_shape, orig_shape)]
    resampled = zoom(data, scale_factors, order=1)

    p_low, p_high = np.percentile(resampled, [0.5, 99.5])
    clipped = np.clip(resampled, p_low, p_high)

    fg_mask = clipped > np.min(clipped)
    mean = clipped[fg_mask].mean() if np.any(fg_mask) else clipped.mean()
    std = clipped[fg_mask].std() if np.any(fg_mask) else clipped.std()
    norm_vol = ((clipped - mean) / (std + 1e-7)).astype(np.float32)

    meta = {
        "orig_shape": orig_shape,
        "orig_orientation": orig_axcodes,
        "voxel_spacing_mm": tuple(round(z, 2) for z in zooms),
        "p05_p995": (round(float(p_low), 2), round(float(p_high), 2)),
    }
    return norm_vol, meta


def preprocess_multimodal(t1_path=None, t2_path=None, target_shape=(64, 128, 128)):
    """
    Fuses co-registered T1-w and T2-w MRI volumes into a [1, 2, 64, 128, 128] tensor.
    Falls back cleanly if only T1-w or only T2-w is supplied.
    """
    if t1_path and t2_path:
        v1, meta1 = process_single_nifti(t1_path, target_shape)
        v2, _ = process_single_nifti(t2_path, target_shape)
        stacked = np.stack([v1, v2], axis=0)[np.newaxis, ...]
        meta1["modality_mode"] = "Dual-Channel (T1-w + T2-w)"
        return stacked, meta1
    elif t1_path:
        v1, meta1 = process_single_nifti(t1_path, target_shape)
        stacked = np.stack([v1, v1], axis=0)[np.newaxis, ...]
        meta1["modality_mode"] = "Single-Channel Fallback (T1-w)"
        return stacked, meta1
    elif t2_path:
        v2, meta2 = process_single_nifti(t2_path, target_shape)
        stacked = np.stack([v2, v2], axis=0)[np.newaxis, ...]
        meta2["modality_mode"] = "Single-Channel Fallback (T2-w)"
        return stacked, meta2
    else:
        raise ValueError("At least one NIfTI file (T1-w or T2-w) must be provided.")