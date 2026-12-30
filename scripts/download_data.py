"""Step 0: download the 28 ONISR files, build persons.parquet, check the counts.

Usage (PowerShell, from the repo root):   python scripts/download_data.py

Download list and size checks: team project "road-accident-severity" (ESILV),
commit f9b60d2, scripts/download_data.py (Sharan Raj JANAKIRAMAN).
Data: ONISR, data.gouv.fr, "Bases de donnees annuelles des accidents corporels
de la circulation routiere", Licence Ouverte 2.0.
Each file's size is checked against the size verified on 2026-11-20, so a broken
or partial download is detected instead of silently used.

Outputs:
  data/raw/<table>-<year>.csv        28 files (not on GitHub)
  data/processed/persons.parquet     one row per person (not on GitHub)
  results/data_checks.csv            counts compared with the team's numbers
"""
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import GROUP_COL, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, TARGET  # noqa: E402

# (local file name, URL, expected size in bytes)
FILES = [
    ("caract-2019.csv", "https://static.data.gouv.fr/resources/base-de-donnees-accidents-corporels-de-la-circulation/20201105-104400/caracteristiques-2019.csv", 6998722),
    ("caract-2020.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2019/20211110-111202/caracteristiques-2020.csv", 5655584),
    ("caract-2021.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2020/20221024-113743/carcteristiques-2021.csv", 7045926),
    ("caract-2022.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2021/20231005-093927/carcteristiques-2022.csv", 6884406),
    ("caract-2023.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2023/20241028-103125/caract-2023.csv", 6591826),
    ("caract-2024.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024/20251021-115900/caract-2024.csv", 6538156),
    ("caract-2025.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2025/20261030-141517/caract-2025.csv", 6622493),
    ("lieux-2019.csv", "https://static.data.gouv.fr/resources/base-de-donnees-accidents-corporels-de-la-circulation/20201105-104338/lieux-2019.csv", 5390071),
    ("lieux-2020.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2019/20211110-111603/lieux-2020.csv", 4521088),
    ("lieux-2021.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2020/20221024-113901/lieux-2021.csv", 5771984),
    ("lieux-2022.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2021/20231005-094112/lieux-2022.csv", 5617313),
    ("lieux-2023.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2023/20241023-153219/lieux-2023.csv", 7176266),
    ("lieux-2024.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024/20251021-115812/lieux-2024.csv", 7070795),
    ("lieux-2025.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2025/20261030-141502/lieux-2025.csv", 7260013),
    ("usagers-2019.csv", "https://static.data.gouv.fr/resources/base-de-donnees-accidents-corporels-de-la-circulation/20201105-104232/usagers-2019.csv", 12454879),
    ("usagers-2020.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2019/20211110-111817/usagers-2020.csv", 10054646),
    ("usagers-2021.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2022/20231009-140337/usagers-2021.csv", 13028412),
    ("usagers-2022.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2021/20231005-094229/usagers-2022.csv", 13013255),
    ("usagers-2023.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2023/20241023-153328/usagers-2023.csv", 13938227),
    ("usagers-2024.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024/20251021-115506/usagers-2024.csv", 13843733),
    ("usagers-2025.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2025/20261030-141441/usagers-2025.csv", 13967977),
    ("vehicules-2019.csv", "https://static.data.gouv.fr/resources/base-de-donnees-accidents-corporels-de-la-circulation/20201105-104310/vehicules-2019.csv", 6921630),
    ("vehicules-2020.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2019/20211110-111722/vehicules-2020.csv", 5492931),
    ("vehicules-2021.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2020/20221024-113925/vehicules-2021.csv", 6202316),
    ("vehicules-2022.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2021/20231005-094147/vehicules-2022.csv", 6021965),
    ("vehicules-2023.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2023/20241023-153253/vehicules-2023.csv", 6431828),
    ("vehicules-2024.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024/20251107-100240/vehicules-2024.csv", 6369908),
    # Republished by ONISR on 2026-12-01 (old URL 20261030-141410 now gives 404). Only change:
    # the line break inside the "id_vehicule" header is gone (1 byte less); data rows are identical.
    ("vehicules-2025.csv", "https://static.data.gouv.fr/resources/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2025/20261201-160555/vehicules-2025.csv", 6450935),
]

# Expected values, from the team project (CONTRIBUTIONS.md and EDA).
EXPECTED = {"people": 871_115, "accidents": 382_721, "ksi_rate_pct": 18.1}


def download(name: str, url: str, size: int) -> None:
    target = RAW_DIR / name
    if target.exists() and target.stat().st_size == size:
        print(f"ok (already there)  {name}")
        return
    print(f"downloading         {name}")
    tmp = target.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    got = tmp.stat().st_size
    if got != size:
        tmp.unlink()
        raise RuntimeError(f"{name}: expected {size} bytes, got {got}. Try again.")
    tmp.replace(target)


def check(persons: pd.DataFrame) -> pd.DataFrame:
    """Compare the built table with the team's numbers; raise if one differs."""
    got = {
        "people": len(persons),
        "accidents": persons[GROUP_COL].nunique(),
        "ksi_rate_pct": round(100 * persons[TARGET].mean(), 1),
    }
    table = pd.DataFrame({"check": list(EXPECTED), "expected": list(EXPECTED.values()),
                          "observed": [got[k] for k in EXPECTED]})
    table["ok"] = table["expected"] == table["observed"]
    return table


def main() -> None:
    from src.upstream.dataset import build_dataset

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url, size in FILES:
        download(name, url, size)
    print(f"Done: {len(FILES)} files in {RAW_DIR}\n")

    print("Building persons.parquet (load, clean, join, target)...")
    persons = build_dataset()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    persons.to_parquet(PROCESSED_DIR / "persons.parquet", index=False)

    table = check(persons)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS_DIR / "data_checks.csv", index=False)
    by_year = (persons.groupby("year")
               .agg(people=(TARGET, "size"), accidents=(GROUP_COL, "nunique"), ksi_rate=(TARGET, "mean"))
               .reset_index())
    by_year.to_csv(RESULTS_DIR / "data_by_year.csv", index=False)

    print(f"persons.parquet: {len(persons):,} people, {persons.shape[1]} columns\n")
    print(table.to_string(index=False))
    print()
    print(by_year.to_string(index=False))
    if not table["ok"].all():
        raise SystemExit("A check failed: compare with the team project before going on.")


if __name__ == "__main__":
    main()
