"""Record reviewed scores and regenerate the pending-slot list from verified logs."""

import argparse
import csv
import json
import os
from pathlib import Path

import summarize


KEY_FIELDS = ("model", "condition", "repetition")
RECOMMENDATION_FIELDS = ("label", "evidence", "uncertainty")
EVIDENCE_LABELS = {"correct", "incorrect", "omitted"}
RECOMMENDATION_LABELS = {"correct", "incorrect", "no_selection"}


def row_key(row):
    return row["model"], row["condition"], int(row["repetition"])


def current_scores(path, expected_fields, valid):
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(expected_fields) <= set(reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing expected columns")
        rows = {}
        for row in reader:
            key = row_key(row)
            if key in rows or key not in valid:
                raise ValueError(f"{path.name}: duplicate or invalid response key {key}")
            rows[key] = {field: row[field] for field in expected_fields}
        return rows


def write_csv(path, fields, rows):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--records-dir", type=Path, help="override the directory holding routed JSONL logs")
    parser.add_argument("--reviews", type=Path, help="JSON array of manually reviewed response rows")
    args = parser.parse_args()
    study = args.study_dir
    design, digest, errors = summarize.load_design(Path(__file__).resolve().parent / "design.json")
    records_dir = args.records_dir or Path(__file__).resolve().parent / "records"
    records = sorted(records_dir.glob("*.jsonl"))
    legacy = [study / f"{name}.jsonl" for name in ("flash", "luna")]
    if not any(path.name.startswith("ovh-gpt-oss-20b-") for path in records):
        legacy.append(study / "oss.jsonl")
    rows = []
    for path in [*filter(Path.is_file, legacy), *records]:
        batch, issues = summarize.read_jsonl(path, digest, design["n_per_cell"], design["prompts"])
        rows.extend(batch)
        errors.extend(issues)
    chosen, duplicates, _ = summarize.collapse(rows)
    if errors or duplicates["duplicate_valid_records"]:
        parser.error(f"resolve raw-log errors before adding scores: {errors or 'duplicate valid response'}")
    valid = {key for key, row in chosen.items() if row["valid"]}

    full_fields = (*KEY_FIELDS, *RECOMMENDATION_FIELDS, *summarize.EVIDENCE_FIELDS)
    recommendation_fields = (*KEY_FIELDS, *RECOMMENDATION_FIELDS)
    evidence_fields = (*KEY_FIELDS, *summarize.EVIDENCE_FIELDS)
    try:
        scores = current_scores(study / "scores.csv", recommendation_fields, valid)
        evidence = current_scores(study / "evidence_scores.csv", evidence_fields, valid)
        new = json.loads(args.reviews.read_text(encoding="utf-8-sig")) if args.reviews else []
        seen = set()
        for row in new:
            if set(row) != set(full_fields):
                raise ValueError("review must supply the three slot keys and all scoring fields")
            key = row_key(row)
            if key not in valid or key in seen:
                raise ValueError(f"duplicate or invalid review key {key}")
            seen.add(key)
            if row["label"] not in RECOMMENDATION_LABELS or not all(row[k].strip() for k in ("evidence", "uncertainty")):
                raise ValueError(f"invalid recommendation review for {key}")
            if any(row[field] not in EVIDENCE_LABELS for field in summarize.EVIDENCE_FIELDS):
                raise ValueError(f"invalid evidence code for {key}")
            for table, fields in ((scores, recommendation_fields), (evidence, evidence_fields)):
                entry = {field: str(row[field]) for field in fields}
                if key in table and table[key] != entry:
                    raise ValueError(f"review conflicts with saved scoring for {key}")
                table[key] = entry
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    if new:
        write_csv(study / "scores.csv", recommendation_fields, scores.values())
        write_csv(study / "evidence_scores.csv", evidence_fields, evidence.values())
    planned = {(model, condition, repetition) for model in summarize.MODELS for condition in design["prompts"]
               for repetition in range(1, design["n_per_cell"] + 1)}
    write_csv(study / "pending_slots.csv", KEY_FIELDS,
              (dict(zip(KEY_FIELDS, slot)) for slot in sorted(planned - valid)))
    print(f"{len(valid)} saved; {len(scores)} recommendations, {len(evidence)} evidence-coded; {len(planned-valid)} pending.")


if __name__ == "__main__":
    main()
