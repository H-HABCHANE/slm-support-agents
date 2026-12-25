"""Télécharge les rapports publics de défauts de la FAA et garde la structure des avions régionaux (ATA 51 à 57).

Source : https://www.faa.gov/av-info/download_SDR (environ 30 Mo par an).
Rien n'est republié : data/sdr/ est ignoré par Git.
    python scripts/fetch_sdr.py                 # 2019 à 2026
    python scripts/fetch_sdr.py --csv DOSSIER   # fichiers déjà téléchargés
"""

import argparse
import tempfile
import urllib.request
from pathlib import Path

from support_agent.config import resolve
from support_agent.repairs import read_csv, save

URL = "https://external.apic4e.faa.gov/sdrs/retrieve/SDR-{}.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("years", nargs="*", type=int, default=list(range(2019, 2027)))
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    reports = {}
    with tempfile.TemporaryDirectory() as tmp:
        for year in a.years:
            path = (a.csv or Path(tmp)) / f"SDR-{year}.csv"
            if not path.exists():
                req = urllib.request.Request(URL.format(year), headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    path.write_bytes(r.read())
            reports |= {r.key: r for r in read_csv(path)}      # un numéro de contrôle = un rapport
            print(year, len(reports), flush=True)
    out = resolve("data/sdr/regional.jsonl.gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(save(sorted(reports.values(), key=lambda r: (r.submitted, r.key)), out), "rapports dans", out)


if __name__ == "__main__":
    main()
