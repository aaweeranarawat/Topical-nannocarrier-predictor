"""extracted_rows.csv -> dataset.csv (ln_rer, InChIKey, missingness flags) + rejection stats.

Imputation is deliberately NOT done here: medians are computed inside each CV fold in
model.py (BUILD.md leakage trap: 'median imputation before the split').

Drug names without a SMILES are resolved through PubChem (cached in drug_lookup.csv).
Anything still unresolved is written to out/unresolved_drugs.csv for a manual fill:
add a row to drug_lookup.csv (name,smiles,inchikey) and re-run.
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey

from pm_values import add_error_columns
from schema import MARINE

OUT = Path("out")
LOOKUP = Path("drug_lookup.csv")
RER_HI, RER_LO = 50, 0.02


def inchikey(smiles):
    """InChIKey for a SMILES string, or None if it is empty or unparseable."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    m = Chem.MolFromSmiles(smiles)
    return MolToInchiKey(m) if m else None


ALIASES = {  # extractor spellings -> a name PubChem resolves
    "3-acetyl-11-keto-beta-boswellic acid": "acetyl-11-keto-beta-boswellic acid",
    "dim-d -1- methane": "3,3'-diindolylmethane",
    "20-protopanaxadiol": "protopanaxadiol",
}


def clean_name(n):
    """Normalise a drug name for lookup: Greek letters spelled out, layer suffixes and parentheticals removed, lower-cased, aliases applied."""
    n = str(n).replace("β", "beta").replace("α", "alpha")
    n = re.sub(r"\s*-\s*(stratum corneum|epidermis|dermis)\s*$", "", n, flags=re.I)  # layer leaked into name
    n = re.sub(r"\(.*?\)", "", n).replace(")", "")  # drop parentheticals e.g. (BDP)
    n = re.sub(r"\s+", " ", n).strip().lower()
    return ALIASES.get(n, n)


def pubchem(name):
    """Look a drug name up on PubChem: returns (isomeric SMILES, InChIKey) or None."""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{requests.utils.quote(name)}/property/CanonicalSMILES,IsomericSMILES,InChIKey/JSON"
    )
    try:
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            return None
        p = r.json()["PropertyTable"]["Properties"][0]
        smi = (
            p.get("IsomericSMILES")
            or p.get("SMILES")
            or p.get("CanonicalSMILES")
            or p.get("ConnectivitySMILES")
        )
        return smi, p.get("InChIKey")
    except Exception:
        return None


def load_lookup():
    """The cached name -> SMILES/InChIKey table (drug_lookup.csv), or an empty one."""
    if LOOKUP.exists():
        return pd.read_csv(LOOKUP, dtype=str).fillna("")
    return pd.DataFrame(columns=["name", "smiles", "inchikey"])


def resolve_drugs(df):
    """Add PubChem lookups for names not yet in drug_lookup.csv (caching them) and return the table."""
    lk = load_lookup()
    known = set(lk.name)
    new = []
    for name in sorted(set(df.drug_clean) - known):
        res = pubchem(name)
        time.sleep(0.25)
        new.append({"name": name, "smiles": res[0] if res else "", "inchikey": res[1] if res else ""})
        print(f"  pubchem {name!r}: {'ok' if res else 'NOT FOUND'}")
    if new:
        lk = pd.concat([lk, pd.DataFrame(new)], ignore_index=True)
        lk.to_csv(LOOKUP, index=False)
    return lk


def main():
    """Build dataset.csv from out/extracted_rows.csv: dedupe, drop non-positive values and manual exclusions, compute RER, resolve drugs to InChIKey, add missingness flags and ± columns; also writes the rejection report."""
    acc = pd.read_csv(OUT / "extracted_rows.csv")
    rej = (
        pd.read_csv(OUT / "rejected_rows.csv")
        if (OUT / "rejected_rows.csv").exists()
        else pd.DataFrame(columns=["reason", "stage"])
    )
    n0 = len(acc)

    # ---- rejection rate (a finding, not housekeeping)
    n_total = len(acc) + len(rej)
    lines = [
        f"extracted records: {n_total}",
        f"accepted: {len(acc)}  rejected: {len(rej)}",
        f"rejection rate: {len(rej) / max(n_total, 1):.1%}",
        "by stage:",
        rej.stage.value_counts().to_string() if len(rej) else "  (none)",
        "top reasons:",
        rej.reason.value_counts().head(10).to_string() if len(rej) else "  (none)",
    ]
    (OUT / "rejection_report.txt").write_text("\n".join(lines))
    print("\n".join(lines))

    # ---- hard drops
    df = acc.drop_duplicates(
        subset=[
            "pmcid",
            "drug_name",
            "carrier_material",
            "timepoint_h",
            "retention_nanocarrier",
            "retention_comparator",
        ]
    ).copy()
    print(f"\ndedupe: {n0} -> {len(df)}")
    bad = (df.retention_comparator <= 0) | (df.retention_nanocarrier <= 0)
    print(f"dropped non-positive retention values: {int(bad.sum())}")
    df = df[~bad].copy()

    if Path("manual_exclusions.csv").exists():  # documented by-hand exclusions
        ex = pd.read_csv("manual_exclusions.csv")
        hit = df.pmcid.isin(ex.pmcid)
        print(f"manual exclusions: {int(hit.sum())} rows ({', '.join(ex.pmcid)})")
        df = df[~hit].copy()
    df["rer"] = df.retention_nanocarrier / df.retention_comparator
    df["ln_rer"] = np.log(df.rer)
    df["rer_flag"] = ((df.rer > RER_HI) | (df.rer < RER_LO)).astype(int)
    df[df.rer_flag == 1].to_csv(OUT / "implausible_rer_to_eyeball.csv", index=False)
    print(
        f"implausible RER (>{RER_HI} or <{RER_LO}) flagged: {int(df.rer_flag.sum())} "
        "-> out/implausible_rer_to_eyeball.csv  (eyeball each, then delete or keep)"
    )

    # ---- drug identity -> InChIKey
    df["drug_clean"] = df.drug_name.map(clean_name)
    df["inchikey"] = df.drug_smiles.map(inchikey)
    lk = resolve_drugs(df[df.inchikey.isna()])
    lk = lk.set_index("name")
    sm, ik = [], []
    for _, r in df.iterrows():
        if r.inchikey:
            sm.append(r.drug_smiles)
            ik.append(r.inchikey)
            continue
        if r.drug_clean in lk.index:
            s = lk.loc[r.drug_clean, "smiles"]
            k = inchikey(s) or lk.loc[r.drug_clean, "inchikey"]
            sm.append(s or None)
            ik.append(k or None)
        else:
            sm.append(None)
            ik.append(None)
    df["smiles_final"] = sm
    df["inchikey"] = ik
    unres = df[df.inchikey.isna() | (df.inchikey == "")]
    unres.drug_clean.value_counts().rename_axis("drug").reset_index(name="rows").to_csv(
        OUT / "unresolved_drugs.csv", index=False
    )
    print(
        f"rows without InChIKey: {len(unres)} ({unres.drug_clean.nunique()} drugs) -> out/unresolved_drugs.csv"
    )
    df = df[df.inchikey.notna() & (df.inchikey != "")].copy()  # can't group-split without identity

    # ---- missingness flags (imputation happens inside CV folds)
    for col in [
        "particle_size_nm",
        "zeta_potential_mv",
        "pdi",
        "encapsulation_efficiency_pct",
        "timepoint_h",
    ]:
        df[f"{col}__missing"] = df[col].isna().astype(int)

    df["marine"] = df.carrier_class.isin(MARINE).astype(int)
    df = add_error_columns(df)  # ± values from the verbatim quotes + paper-level SD/SEM and n (no API calls)
    print(
        f"± parsed on both arms: {int(df.relerr_ln_rer.notna().sum())} rows; se_ln_rer available: {int(df.se_ln_rer.notna().sum())}; "
        f"err_type: {df.drop_duplicates('pmcid').err_type.value_counts().to_dict()}"
    )
    df.to_csv("dataset.csv", index=False)
    print(
        f"\ndataset.csv: {len(df)} rows, {df.inchikey.nunique()} unique molecules, "
        f"{int(df.marine.sum())} marine rows, {df.pmcid.nunique()} papers"
    )
    print(df.ln_rer.describe().round(3).to_string())


if __name__ == "__main__":
    main()
