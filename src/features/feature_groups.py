"""Feature-group classification for vitals-only distillation and SHAP summaries."""

from typing import Dict, List

METADATA_COLS = {"patient_id", "ICULOS", "SepsisLabel", "hospital_source"}

DEMOGRAPHIC_COLS = {"Age", "Gender", "Unit1", "Unit2", "HospAdmTime"}

VITAL_BASE_COLS = ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp")

LAB_BASE_COLS = (
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets", "EtCO2", "PaO2",
)

# Verified against src/features/clinical_scores.py:
# NOTE: sirs_resp checks PaCO2 < 32, so it is excluded from vitals-only.
VITALS_ONLY_SCORE_COLS = {
    "score_shock_index",
    "score_modified_shock_index",
    "score_age_shock_index",
    "score_pulse_pressure",
    "score_imputed_map",
    "sirs_temp",
    "sirs_hr",
    "qsofa_resp",
    "qsofa_sbp",
    "qsofa_score",
}

LAB_USING_SCORE_COLS = {
    "score_bun_cr_ratio",
    "score_pf_ratio",
    "sirs_resp",
    "sirs_wbc",
    "sirs_score",
    "sirs_positive",
}

MISSINGNESS_TOKENS = ("_is_measured", "_meas_count_", "_hours_since_last_meas", "missing")


def is_missingness_feature(name: str) -> bool:
    return any(tok in name for tok in MISSINGNESS_TOKENS)


def _match_prefix(name: str, bases: tuple) -> bool:
    for base in bases:
        if name == base or name.startswith(base + "_"):
            return True
    return False


def classify_feature(name: str) -> str:
    """
    Returns one of:
      'demographics', 'vitals', 'labs', 'clinical_scores_vitals',
      'clinical_scores_labs', 'missingness_vitals', 'missingness_labs', 'other'
    """
    if name in DEMOGRAPHIC_COLS:
        return "demographics"
    if name in VITALS_ONLY_SCORE_COLS:
        return "clinical_scores_vitals"
    if name in LAB_USING_SCORE_COLS:
        return "clinical_scores_labs"

    if is_missingness_feature(name):
        if _match_prefix(name, LAB_BASE_COLS):
            return "missingness_labs"
        if _match_prefix(name, VITAL_BASE_COLS):
            return "missingness_vitals"
        return "missingness_labs"

    if _match_prefix(name, VITAL_BASE_COLS):
        return "vitals"
    if _match_prefix(name, LAB_BASE_COLS):
        return "labs"
    return "other"


def get_vitals_only_columns(feature_cols: List[str]) -> List[str]:
    """
    Strictly returns ONLY features that require zero laboratory draws.
    Any unknown column is excluded conservatively to prevent leakage.
    """
    allowed = {"demographics", "vitals", "clinical_scores_vitals", "missingness_vitals"}
    return [c for c in feature_cols if c not in METADATA_COLS and classify_feature(c) in allowed]


def get_group_breakdown(feature_cols: List[str]) -> Dict[str, List[str]]:
    """Groups feature names into human-readable categories."""
    groups: Dict[str, List[str]] = {
        "vitals": [],
        "labs": [],
        "clinical_scores_vitals": [],
        "clinical_scores_labs": [],
        "missingness_vitals": [],
        "missingness_labs": [],
        "demographics": [],
        "other": [],
    }
    for c in feature_cols:
        if c in METADATA_COLS:
            continue
        groups[classify_feature(c)].append(c)
    return groups
