import argparse
from pathlib import Path

import httpx
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send a generated batch to ModelSentinel"
    )
    parser.add_argument(
        "batch",
        choices=["feature_drift", "concept_drift"],
        help="Unlabelled feature drift or labelled concept-shift demo batch",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8100/monitor")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    csv_path = project_root / "data" / "processed" / f"{args.batch}.csv"
    records = pd.read_csv(csv_path).to_dict(orient="records")
    response = httpx.post(args.url, json={"records": records}, timeout=180)
    print(f"HTTP {response.status_code}")
    print(response.text)
    response.raise_for_status()


if __name__ == "__main__":
    main()
