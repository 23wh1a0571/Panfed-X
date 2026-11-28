import os
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from core.preprocess import preprocess_nifti


class PancreasMRIDataset(Dataset):
    """
    Loads real NIfTI MRI scans from a CSV manifest and caches standardized
    (1, 64, 128, 128) tensors to disk for rapid 3D training.
    CSV columns required: patient_id, filepath, label, hospital_id
    """
    def __init__(self, records, cache_dir="data/cached_tensors"):
        self.records = records
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        pid = rec["patient_id"]
        cache_path = os.path.join(self.cache_dir, f"{pid}.npy")

        if os.path.exists(cache_path):
            vol = np.load(cache_path)
        else:
            # preprocess_nifti returns [1, 1, 64, 128, 128] -> squeeze batch dim to [1, 64, 128, 128]
            vol = preprocess_nifti(rec["filepath"])[0]
            np.save(cache_path, vol)

        label = int(rec["label"])
        return torch.tensor(vol, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def load_manifest_splits(manifest_path="data/manifest.csv"):
    """
    Splits records by `hospital_id` (e.g., Node_A, Node_B, Node_C) for Federated Learning,
    and reserves a held-out validation split (`Val`).
    """
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Create a CSV with headers: "
            "patient_id,filepath,label,hospital_id"
        )

    hospital_groups = {}
    val_records = []

    with open(manifest_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            hosp = row["hospital_id"].strip()
            if hosp.lower() == "val":
                val_records.append(row)
            else:
                hospital_groups.setdefault(hosp, []).append(row)

    return hospital_groups, val_records