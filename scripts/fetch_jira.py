"""Télécharge les tickets « Bug » d'un projet du Jira public d'Apache (lecture seule, sans compte).

Les textes restent en local (data/jira/ est ignoré par Git) ; seuls les résultats agrégés sont publiés.
    python scripts/fetch_jira.py YARN HDFS KAFKA
"""

import gzip
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

URL = "https://issues.apache.org/jira/rest/api/2/search"
FIELDS = "summary,description,components,created,resolutiondate,resolution,issuelinks"
OUT = Path(__file__).resolve().parents[1] / "data" / "jira"
PAGE = 500


def get(params: dict) -> dict:
    url = URL + "?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except OSError as e:
            print(f"  nouvel essai ({e})", file=sys.stderr, flush=True)
            time.sleep(5 * 2**attempt)
    raise SystemExit("Jira ne répond pas")


def simplify(issue: dict) -> dict:
    f = issue["fields"]
    duplicates = []
    for link in f.get("issuelinks") or []:
        if link["type"]["name"] == "Duplicate":
            other = link.get("outwardIssue") or link.get("inwardIssue")
            if other:
                duplicates.append(other["key"])
    return {
        "key": issue["key"],
        "summary": f.get("summary") or "",
        "description": f.get("description") or "",
        "components": [c["name"] for c in f.get("components") or []],
        "created": f["created"],
        "resolved": f.get("resolutiondate"),
        "resolution": (f.get("resolution") or {}).get("name"),
        "duplicates": duplicates,
    }


def main(projects: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for project in projects:
        issues, start, total = [], 0, 1
        while start < total:
            page = get({"jql": f"project={project} AND issuetype=Bug ORDER BY key ASC",
                        "startAt": start, "maxResults": PAGE, "fields": FIELDS})
            if not page["issues"]:
                break
            total = page["total"]
            start += len(page["issues"])
            issues += [simplify(i) for i in page["issues"]]
            print(f"{project} {start}/{total}", flush=True)
            time.sleep(1)
        with gzip.open(OUT / f"{project}.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in issues)


if __name__ == "__main__":
    main(sys.argv[1:] or ["YARN", "HDFS", "KAFKA", "HBASE", "HADOOP"])
