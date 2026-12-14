from typing import Literal

from pydantic import BaseModel, Field

CarrierClass = Literal[
    "chitosan",
    "alginate",
    "chitosan_alginate",
    "carrageenan",
    "fucoidan",
    "liposome",
    "niosome",
    "ethosome",
    "transfersome",
    "SLN",
    "NLC",
    "nanoemulsion",
    "PLGA",
    "polymeric_other",
    "other",
]

Comparator = Literal[
    "plain_cream",
    "gel",
    "ointment",
    "solution",
    "free_drug_suspension",
    "conventional_other",
]

SkinModel = Literal[
    "human_cadaver",
    "porcine_ear",
    "rat",
    "mouse",
    "reconstructed_epidermis",
    "other",
]

Unit = Literal["ug_cm2", "ug_g_tissue", "percent_applied_dose", "fold_change_only"]

MARINE = ["chitosan", "alginate", "chitosan_alginate", "carrageenan", "fucoidan"]


class RetentionRecord(BaseModel):
    """One nanocarrier-vs-comparator retention comparison from one paper."""

    # ---- provenance: required, this is what the judge checks against
    evidence_quote: str = Field(
        description="Verbatim text copied from the paper containing BOTH retention "
        "values. Copy exactly, do not paraphrase. 1-3 sentences, or the "
        "table row as written."
    )

    # ---- payload
    drug_name: str
    drug_smiles: str | None = Field(
        default=None,
        description="Only if the paper itself prints a SMILES string; otherwise null. "
        "Never write one from memory.",
    )

    # ---- carrier
    carrier_class: CarrierClass
    carrier_material: str  # as the paper names it
    particle_size_nm: float | None = None
    zeta_potential_mv: float | None = None
    pdi: float | None = None
    encapsulation_efficiency_pct: float | None = None

    # ---- experiment
    skin_model: SkinModel
    timepoint_h: float | None = None
    applied_dose: str | None = None

    # ---- the numbers
    retention_nanocarrier: float
    retention_comparator: float
    retention_unit: Unit
    comparator_type: Comparator

    # ---- optional secondary endpoint
    permeation_nanocarrier: float | None = None
    permeation_comparator: float | None = None


class Extraction(BaseModel):
    """All qualifying comparisons in one paper (empty list if none)."""

    records: list[RetentionRecord]


class Verdict(BaseModel):
    verdict: Literal["accept", "reject"]
    reason: str
