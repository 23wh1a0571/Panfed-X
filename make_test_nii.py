import os
import numpy as np
import nibabel as nib

def make_test_nifti():
    os.makedirs("data/test_scans", exist_ok=True)
    rng = np.random.default_rng(101)

    # Create a 3D abdominal volume (64 slices, 128x128 pixels)
    vol = rng.normal(0.15, 0.04, size=(64, 128, 128)).astype(np.float32)

    # Add realistic surrounding background organs (liver/spine intensity cues)
    vol[15:50, 20:55, 15:45] += 0.35   # Liver region
    vol[10:55, 95:115, 55:75] += 0.55  # Spine region

    # Add the Pancreas body & head
    vol[22:42, 52:78, 42:88] += 0.65

    # Add a clear High-Risk Cystic Lesion (>30 mm) inside the pancreatic head
    zz, yy, xx = np.ogrid[:64, :128, :128]
    cyst_sphere = ((zz - 32) / 9.0) ** 2 + ((yy - 65) / 16.0) ** 2 + ((xx - 64) / 16.0) ** 2 <= 1.0
    vol[cyst_sphere] += 1.65

    # Save with standard 1.0 mm isometric RAS+ affine header
    affine = np.eye(4, dtype=np.float32)
    nifti_img = nib.Nifti1Image(vol, affine)

    out_path = "data/test_scans/patient_test_cyst.nii.gz"
    nib.save(nifti_img, out_path)
    print(f"Ready! Upload this file in your PanFed-X app: {os.path.abspath(out_path)}")

if __name__ == "__main__":
    make_test_nifti()