# Source: team project "road-accident-severity" (ESILV), commit f9b60d2
#   https://github.com/Sharankohli/road-accident-severity/blob/f9b60d2/src/data/make_dataset.py
# Original author: Sharan Raj JANAKIRAMAN (M1)
# Reused for the personal extension "accident-model-monitoring" (Dan Fotsing).
# Changes: import paths; the ~2,000-person sample file and main() are removed;
#          build_dataset() returns the table instead of writing it.
# The team repository has no licence: ask teammates before publishing this code.
"""Build the person-level table: one row per person, target KSI, no grav."""
import numpy as np
import pandas as pd

from src.config import TARGET
from src.upstream.join import build_persons

# Columns removed, with the reason. Keeping reasons in code makes the choice defendable.
DROP = {
    "grav": "the outcome itself -> replaced by KSI (keeping it = target leakage)",
    "id_usager": "official person ID, only from 2021 -> replaced by person_id",
    "num_veh": "vehicle letter inside the accident (A, B, ...), no meaning",
    "an": "same as year",
    "adr": "free-text address",
    "voie": "free-text road number/name",
    "v1": "road number suffix (bis, ter)",
    "v2": "road letter suffix",
    "pr": "road marker number (location detail, no meaning across roads)",
    "pr1": "distance to road marker",
    "lartpc": "central reservation width: 99.8% missing (EDA section 2)",
    "occutc": "public-transport passenger count: 98.7% missing (EDA section 2)",
}

# Valid ranges, from domain knowledge (not learned from the data, so applying
# them to every year is not leakage). Values outside become missing.
VMA_RANGE = (10, 130)   # French speed limits; 1-9 and 140-901 km/h are typing errors
MAX_AGE = 100           # 215 training people were "older than 100", up to 120


def fix_implausible(df: pd.DataFrame) -> pd.DataFrame:
    """Turn impossible speed limits and ages into missing values (see EDA section 3)."""
    out = df.copy()
    out["vma"] = out["vma"].where(out["vma"].between(*VMA_RANGE))
    age = out["year"] - out["an_nais"]
    out["an_nais"] = out["an_nais"].where(~(age > MAX_AGE))
    return out


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """Add KSI (1 = killed or hospitalised > 24 h, else 0) and remove people with unknown severity.

    grav codes: 1 unharmed, 2 killed, 3 hospitalised, 4 slightly injured.
    The codes are NOT in severity order, so we map them explicitly.
    """
    known = df[df["grav"].notna()].copy()
    known[TARGET] = known["grav"].isin(["2", "3"]).astype(np.int8)
    return known


def build_dataset() -> pd.DataFrame:
    """All years, one row per person, ready to save as persons.parquet."""
    persons = make_target(build_persons())
    return fix_implausible(persons.drop(columns=list(DROP)))
