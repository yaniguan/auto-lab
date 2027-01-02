"""The single place that records which LabAtlas release and dataset revision Auto-Lab targets."""

from __future__ import annotations

LABATLAS_REPO_URL = "https://github.com/CSU-JPG/LabAtlas"
LABATLAS_TAG = "v0.1.0"
LABATLAS_COMMIT = "18bf059d4edd5a1cf1ab28050ed727d0aee459bd"
LABATLAS_PAPER_URL = "https://arxiv.org/abs/2612.35038"
LABATLAS_LICENSE = "Apache-2.0"

LABATLAS_DATASET_ID = "CSU-JPG/LabAtlas"
LABATLAS_DATASET_REVISION = "6b4503aded38d77d74878a496420d48ccc308f78"

# Runtime versions the LabAtlas release pins (docs/setup.md, simbench/harbor/entry.py).
HARBOR_VERSION = "0.23.0"
ISAAC_SIM_VERSION = "6.2.0"
ISAAC_SIM_TESTED_DRIVER = "595.58.03"
ISAAC_SIM_TESTED_DRIVER_TUPLE = (595, 58, 3)
ISAAC_IMAGE = "labatlas-isaac:6.2.0"
AGENT_IMAGE_PREFIX = "labatlas-agent:"

# Environment variables.
ENV_ROOT = "LABATLAS_ROOT"
ENV_RUNS = "LABATLAS_RUNS"

# Counts the pinned release must reproduce.
EXPECTED_TASKS = 45
EXPECTED_CRITERIA = 353
EXPECTED_DISCIPLINES = 8

# Evidence-type totals reported in the LabAtlas paper. The per-criterion labels behind
# them are not published; these numbers are only used to compare against Auto-Lab's own
# classification.
PAPER_EVIDENCE_TYPE_COUNTS = {
    "object_handling": 123,
    "apparatus_control": 68,
    "sample_processing": 67,
    "process_response": 41,
    "quantitative_readout": 54,
}
PAPER_GAP = {
    "protocols_with_operation_and_observation": 34,
    "handling_control": {"met": 81, "missing_observation": 24, "rate": 0.296},
    "handling_control_sample_processing": {"met": 70, "missing_observation": 14, "rate": 0.200},
}
