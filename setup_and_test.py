import os
import csv
import numpy as np
import nibabel as nib


def create_init_files():
    for pkg in ["core", "federated"]:
        os.makedirs(pkg, exist_ok=True)
        init_path = os.path.join(pkg, "__init__.py")
        if not os.path.exists(init_path):
            open(init_path, "w").close()


def generate_synthetic_nifti_cohort():
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # 9 scans across 3 hospital nodes + validation split
    samples = [
        ("P001", 0, "Node_A"),
        ("P002", 1, "Node_A"),
        ("P003", 0, "Node_B"),
        ("P004", 1, "Node_B"),
        ("P005", 2, "Node_B"),
        ("P006", 2, "Node_C"),
        ("P007", 0, "Val"),
        ("P008", 1, "Val"),
        ("P009", 2, "Val"),
    ]

    rng = np.random.default_rng(42)
    rows = []

    for pid, label, hospital in samples:
        # Simulate a 3D abdominal volume (64, 128, 128) with an embedded pancreas & cyst intensity signature
        vol = rng.normal(0.1, 0.05, size=(64, 128, 128)).astype(np.float32)
        # Pancreatic region intensity
        vol[20:44, 45:80, 40:90] += 0.6
        # Cystic lesion intensity scaled by risk tier (0=No Risk, 1=Low Risk, 2=High Risk)
        if label == 1:
            vol[28:35, 58:66, 60:68] += 0.8
        elif label == 2:
            vol[25:39, 52:72, 55:75] += 1.5

        affine = np.eye(4, dtype=np.float32)
        nifti_img = nib.Nifti1Image(vol, affine)
        filepath = f"data/raw/{pid}.nii.gz"
        nib.save(nifti_img, filepath)
        rows.append([pid, filepath, label, hospital])

    with open("data/manifest.csv", mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_id", "filepath", "label", "hospital_id"])
        writer.writerows(rows)

    print("[Setup Complete] Created packages, 9 NIfTI test scans in data/raw/, and data/manifest.csv.")


if __name__ == "__main__":
    create_init_files()
    generate_synthetic_nifti_cohort()