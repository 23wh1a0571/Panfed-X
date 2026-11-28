"""
PanFed-X Model Context Protocol (MCP) Server
Exposes automated FHIR EHR lookup, NIfTI 3D MRI diagnostics, specialist routing,
and ABDM scheme verification as standard MCP tools.
"""
import os
import torch
import torch.nn.functional as F
import numpy as np

from core.model import DenseNet121_3D
from core.preprocess import preprocess_multimodal
from core.segment import extract_pancreas_roi_and_morphometrics
from core.connectors import (
    fetch_fhir_patient_bundle,
    auto_assign_specialist,
    save_second_opinion,
    get_patient_extras,
    update_patient_extras,
)
from core.db import get_all_reports

try:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("PanFed-X Clinical MCP Server")
except ImportError:
    # Graceful fallback wrapper if standalone mcp package is not yet installed
    class _FallbackMCP:
        def tool(self):
            return lambda fn: fn
        def run(self):
            print("Install `mcp` (`pip install mcp`) to run stdio/SSE MCP transport.")
    mcp = _FallbackMCP()


@mcp.tool()
def mcp_fetch_ehr_and_abdm(patient_id: str) -> dict:
    """Automatically fetches HL7 FHIR labs (CA 19-9, CEA, HbA1c), prior cyst size, and ABDM health scheme eligibility."""
    return fetch_fhir_patient_bundle(patient_id)


@mcp.tool()
def mcp_analyze_nii_scan(nii_path: str, patient_id: str = "P009") -> dict:
    """Runs 3D pancreas/cyst segmentation & DenseNet121_3D classification on a real .nii or .nii.gz MRI file."""
    if not os.path.exists(nii_path) or not nii_path.lower().endswith((".nii", ".nii.gz")):
        return {"error": "Valid .nii or .nii.gz file path is required."}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vol_tensor, prep_meta = preprocess_multimodal(t1_path=nii_path)
    roi_tensor, _, morph = extract_pancreas_roi_and_morphometrics(vol_tensor, device=device)

    model = DenseNet121_3D(in_channels=2, num_classes=3).to(device)
    ckpt = "models/fed_global_densenet121.pth"
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
    model.eval()

    with torch.no_grad():
        probs = F.softmax(model(roi_tensor.to(device)), dim=1)[0].cpu().numpy()

    ehr = fetch_fhir_patient_bundle(patient_id)
    return {
        "patient_id": patient_id.upper(),
        "modality": prep_meta.get("modality_mode"),
        "morphometrics": morph,
        "imaging_probs": [round(float(p), 3) for p in probs],
        "ehr_labs": {"ca199": ehr["ca199"], "cea": ehr["cea"], "hba1c": ehr["hba1c"]},
        "abdm_scheme": ehr["scheme"],
    }


@mcp.tool()
def mcp_route_tumor_board(patient_id: str, clinical_note: str, hold_patient_release: bool = True) -> dict:
    """Auto-assigns the least-loaded specialist, logs a tumor board note, and applies anxiety-buffered release hold."""
    reports = get_all_reports()
    specialist = auto_assign_specialist(reports)
    save_second_opinion(
        patient_id=patient_id,
        author_name="PanFed-X MCP Agent",
        dept="Automated Triage",
        assigned_to=specialist["name"],
        note=clinical_note,
    )
    if hold_patient_release:
        update_patient_extras(patient_id, release_approved=False)
    extras = get_patient_extras(patient_id)
    return {
        "status": "Routed",
        "assigned_specialist": specialist,
        "caregiver_code": extras["caregiver_code"],
        "anxiety_buffer_hold": hold_patient_release,
    }


if __name__ == "__main__":
    mcp.run()