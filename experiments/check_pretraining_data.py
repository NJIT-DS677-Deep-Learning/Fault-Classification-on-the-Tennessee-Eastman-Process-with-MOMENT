"""Check that the Tennessee Eastman Process is not in MOMENT's pretraining data.

Lists every file in the Time Series Pile (AutonLab/Timeseries-PILE) and searches
the names for TEP-related terms. Saves the result to pretraining_data_check.txt.
"""

import re
from collections import Counter
from datetime import date
from pathlib import Path

from huggingface_hub import list_repo_files

REPO = "AutonLab/Timeseries-PILE"
SEARCH = re.compile(r"tennessee|eastman|(^|[^a-z])tep([^a-z]|$)|te[_\- ]?process", re.IGNORECASE)

files = list_repo_files(REPO, repo_type="dataset")
matches = [f for f in files if SEARCH.search(f)]
collections = Counter("/".join(f.split("/")[:2]) for f in files if "/" in f)

lines = [
    f"Pretraining data check, {date.today()}",
    f"Corpus: {REPO}",
    f"Files checked: {len(files)}",
    "Files per collection:",
    *[f"  {name}: {count}" for name, count in sorted(collections.items())],
    f"TEP-related matches: {matches if matches else 'none'}",
]

report = "\n".join(lines)
print(report)

out = Path(__file__).with_name("pretraining_data_check.txt")
out.write_text(report + "\n")
print(f"\nSaved to {out}")
