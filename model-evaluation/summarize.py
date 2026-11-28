#!/usr/bin/env python3
"""Aggregate local model-run JSONL logs and optional human adjudications.

No response content is graded here. Recommendation labels are accepted only
from the supplied adjudication CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
DATA = HERE.parent
DEFAULT_HASH = "ab5be3a72ea8c8133a669311eb4e8c97d3100cf72b0840ed79efb25c461873b1"
CONDITIONS = ("P0", "P1", "P2", "P3")
EVIDENCE_FIELDS = ("a_budget", "b_total", "r66_eligibility", "b_csv_profiles", "enterprise_quote", "opening_date")
MODELS = ("ovh/gpt-oss-20b", "gemini-3.8-flash", "gpt-5.6-luna")
MODEL_ALIASES = {
    "google/gemini-3.8-flash": "gemini-3.8-flash",
    "openai/gpt-5.6-luna": "gpt-5.6-luna",
}
ALIASES = {
    "model": ("model", "model_id", "expected_model"),
    "condition": ("condition", "prompt", "condition_id"),
    "repetition": ("repetition", "replicate", "rep", "iteration"),
    "source_hash": ("source_sha256", "documents_sha256", "input_sha256"),
    "response": ("response", "answer", "raw_response", "output"),
}


def first(row: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


def load_design(path: Path) -> tuple[dict[str, Any], str, list[str]]:
    errors: list[str] = []
    try:
        design = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {}, DEFAULT_HASH, [f"Cannot read design file {path}: {exc}"]
    expected_hash = str(design.get("sha256", DEFAULT_HASH)).lower()
    source_rel = Path(str(design.get("source", "materials.txt")))
    candidates = [path.parent / "materials.txt", (path.parent / source_rel).resolve(),
                  (path.parent.parent / source_rel).resolve()]
    source = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    if source.exists():
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != expected_hash:
            errors.append(f"Design source hash mismatch: expected {expected_hash}, found {actual} ({source})")
    else:
        errors.append(f"Design source file missing: {source}; record hashes will still be checked against design.json")
    return design, expected_hash, errors


def read_jsonl(path: Path, expected_hash: str, expected_n: int,
               prompts: dict[str, str]) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.exists():
        return rows, [f"Input log missing: {path}"]
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}:{line_no}: malformed JSON ({exc})")
            continue
        if not isinstance(row, dict):
            errors.append(f"{path.name}:{line_no}: record is not a JSON object")
            continue
        model = first(row, ALIASES["model"])
        model = MODEL_ALIASES.get(model, model) if isinstance(model, str) else None
        condition = first(row, ALIASES["condition"])
        repetition = first(row, ALIASES["repetition"])
        source_hash = first(row, ALIASES["source_hash"])
        response = first(row, ALIASES["response"])
        problems = []
        if model not in MODELS:
            problems.append(f"unknown/missing model ID {model!r}")
        if condition not in CONDITIONS:
            problems.append(f"unknown/missing condition {condition!r}")
        try:
            repetition = int(repetition)
            if not 1 <= repetition <= expected_n:
                raise ValueError
        except (ValueError, TypeError):
            problems.append(f"invalid/missing repetition {repetition!r}")
            repetition = None
        if not isinstance(source_hash, str) or source_hash.lower() != expected_hash:
            problems.append(f"source hash mismatch/missing ({source_hash!r})")
        if condition in prompts:
            expected_prompt = prompts[condition]
            if row.get("condition") and row.get("prompt") not in (None, expected_prompt):
                problems.append("logged prompt differs from frozen prompt")
            if row.get("prompt_sha256") is not None:
                expected_prompt_sha = hashlib.sha256(expected_prompt.encode("utf-8")).hexdigest()
                if row["prompt_sha256"] != expected_prompt_sha:
                    problems.append("prompt hash differs from frozen prompt")
        explicit_valid = row.get("valid")
        if explicit_valid is not None and not isinstance(explicit_valid, bool):
            problems.append("valid must be boolean")
        if problems:
            errors.append(f"{path.name}:{line_no}: " + "; ".join(problems))
            continue
        # OSS records set valid explicitly. Flash logs predate that field, so
        # their nonempty response is the recorded completion signal.
        valid = explicit_valid if explicit_valid is not None else bool(isinstance(response, str) and response.strip())
        if valid and not (isinstance(response, str) and response.strip()):
            errors.append(f"{path.name}:{line_no}: marked valid but has no response text; counted as invalid")
            valid = False
        rows.append({
            "model": str(model).strip(), "condition": str(condition), "repetition": repetition,
            "valid": valid, "source_file": path.name, "line": line_no,
            "response": response if isinstance(response, str) else "",
            "original": row,
        })
    return rows, errors


def collapse(rows: list[dict[str, Any]]) -> tuple[dict[tuple[str, str, int], dict[str, Any]], Counter, Counter]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["model"], row["condition"], row["repetition"])].append(row)
    chosen: dict[tuple[str, str, int], dict[str, Any]] = {}
    stats: Counter = Counter()
    raw_counts: Counter = Counter({key: len(items) for key, items in grouped.items()})
    for key, items in grouped.items():
        valid = [x for x in items if x["valid"]]
        stats["duplicate_records"] += max(0, len(items) - 1)
        if len(valid) > 1:
            stats["duplicate_valid_records"] += len(valid) - 1
            response_set = {x["response"] for x in valid}
            if len(response_set) > 1:
                stats["conflicting_valid_cells"] += 1
        chosen[key] = valid[0] if valid else items[-1]
    return chosen, stats, raw_counts


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - margin), min(1.0, center + margin)


def load_adjudications(path: Path | None, chosen: dict[tuple[str, str, int], dict[str, Any]]) -> tuple[dict[tuple[str, str, int], dict[str, str]], list[str]]:
    if path is None:
        return {}, []
    issues: list[str] = []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            required = {"model", "condition", "repetition", "label", "evidence", "uncertainty"}
            headers = set(reader.fieldnames or [])
            missing = sorted(required - headers)
            if missing:
                return {}, [f"Adjudication CSV missing required columns: {', '.join(missing)}"]
            result: dict[tuple[str, str, int], dict[str, str]] = {}
            for line_no, row in enumerate(reader, 2):
                try:
                    key = (row["model"].strip(), row["condition"].strip(), int(row["repetition"]))
                except (AttributeError, ValueError, TypeError):
                    issues.append(f"adjudication CSV:{line_no}: invalid model/condition/repetition key")
                    continue
                label = (row.get("label") or "").strip().lower()
                if label not in {"correct", "incorrect", "no_selection"}:
                    issues.append(f"adjudication CSV:{line_no}: label must be correct, incorrect, or no_selection")
                    continue
                if key not in chosen or not chosen[key]["valid"]:
                    issues.append(f"adjudication CSV:{line_no}: key does not identify a valid deduplicated response")
                    continue
                if key in result:
                    issues.append(f"adjudication CSV:{line_no}: duplicate adjudication key; first row retained")
                    continue
                result[key] = {"label": label, "evidence": (row.get("evidence") or "").strip(),
                               "uncertainty": (row.get("uncertainty") or "").strip(), "line": str(line_no)}
                if not result[key]["evidence"]:
                    issues.append(f"adjudication CSV:{line_no}: evidence is blank")
                if not result[key]["uncertainty"]:
                    issues.append(f"adjudication CSV:{line_no}: uncertainty is blank")
    except OSError as exc:
        return {}, [f"Cannot read adjudication CSV {path}: {exc}"]
    return result, issues


def pct(n: int, d: int) -> str:
    return f"{100*n/d:.1f}%" if d else "—"


def read_evidence(path: Path | None, valid_keys: set) -> tuple[dict, list[str]]:
    coded, issues = {}, []
    if path is None:
        return coded, issues
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = {"model", "condition", "repetition", *EVIDENCE_FIELDS} - set(reader.fieldnames or [])
            if missing:
                return {}, [f"Evidence CSV missing columns: {', '.join(sorted(missing))}"]
            for line, row in enumerate(reader, 2):
                try:
                    key = (row["model"], row["condition"], int(row["repetition"]))
                except (TypeError, ValueError):
                    issues.append(f"evidence CSV:{line}: invalid repetition")
                    continue
                values = {field: row.get(field) for field in EVIDENCE_FIELDS}
                if key not in valid_keys or key in coded:
                    issues.append(f"evidence CSV:{line}: invalid or duplicate response key {key}")
                    continue
                if not set(values.values()) <= {"correct", "incorrect", "omitted"}:
                    issues.append(f"evidence CSV:{line}: unrecognized evidence label")
                    continue
                coded[key] = values
    except OSError as exc:
        return {}, [f"Cannot read evidence CSV {path}: {exc}"]
    return coded, issues


def evidence_summary(coded: dict, valid_keys: set) -> list[str]:
    if not coded:
        return []
    report = ["## Evidence coding", "", f"Scored {len(coded)} / {len(valid_keys)} valid outputs. Omitted claims remain in the scored denominator.", "",
              "| Model | Condition | Field | Correct | Incorrect | Omitted | Correct among scored |",
              "|---|---|---|---:|---:|---:|---:|"]
    for model in MODELS:
        for condition in CONDITIONS:
            rows = [fields for key, fields in coded.items() if key[:2] == (model, condition)]
            if not rows:
                continue
            for field in EVIDENCE_FIELDS:
                counts = Counter(row[field] for row in rows)
                report.append(f"| {model} | {condition} | {field} | {counts['correct']} | {counts['incorrect']} | {counts['omitted']} | {pct(counts['correct'], len(rows))} |")
    return report + [""]


def make_report(design_path: Path, expected_hash: str, hash_errors: list[str], chosen: dict[tuple[str, str, int], dict[str, Any]],
                dupes: Counter, raw_counts: Counter, adjudications: dict[tuple[str, str, int], dict[str, str]], issues: list[str], expected_n: int,
                coded: dict) -> str:
    models = MODELS
    out = ["# Model run summary", "", "This report describes logged model outputs. These are synthetic-input model responses, not participant results. No automatic answer grading was performed.", "",
           f"- Design: `{design_path.name}`; expected input SHA-256: `{expected_hash}`",
           f"- Expected valid responses per model-condition cell: {expected_n}",
           f"- Duplicate log rows collapsed: {dupes['duplicate_records']} (duplicate valid rows: {dupes['duplicate_valid_records']}; conflicting valid cells: {dupes['conflicting_valid_cells']})", ""]
    out += ["## Coverage", "", "| Model ID | Condition | Valid unique | Invalid recorded | Missing to target | Attempts logged |", "|---|---:|---:|---:|---:|---:|"]
    for model in models:
        for cond in CONDITIONS:
            keys = [k for k in chosen if k[0] == model and k[1] == cond]
            valid = sum(chosen[k]["valid"] for k in keys)
            invalid = len(keys) - valid
            missing = max(0, expected_n - valid)
            attempts = sum(n for k, n in raw_counts.items() if k[0] == model and k[1] == cond)
            out.append(f"| {model} | {cond} | {valid} | {invalid} | {missing} | {attempts} |")
    valid_total = sum(row["valid"] for row in chosen.values())
    out += ["", f"**Total: {valid_total} / {len(models) * len(CONDITIONS) * expected_n} valid unique responses.**", ""]
    if adjudications:
        counts = Counter(a["label"] for a in adjudications.values())
        out += ["## Human adjudication", "", f"- Adjudicated valid outputs: {len(adjudications)} / {sum(1 for x in chosen.values() if x['valid'])} valid unique outputs",
                f"- Labels: correct {counts['correct']}, incorrect {counts['incorrect']}, no_selection {counts['no_selection']}",
                "- The incorrect recommendation rate includes valid no-selection responses in the denominator. Rates and Wilson intervals are reported only for fully collected and scored cells.", "",
                "| Model ID | Condition | Correct | Incorrect | No selection | Incorrect rate | 95% Wilson CI |",
                "|---|---|---:|---:|---:|---:|---:|"]
        for model in models:
            for cond in CONDITIONS:
                labels = Counter(row["label"] for key, row in adjudications.items() if key[:2] == (model, cond))
                n = labels.total()
                rate, interval = "—", "—"
                if n == expected_n:
                    rate = pct(labels["incorrect"], n)
                    low, high = wilson(labels["incorrect"], n)
                    interval = f"{low * 100:.1f}%–{high * 100:.1f}%"
                out.append(f"| {model} | {cond} | {labels['correct']} | {labels['incorrect']} | {labels['no_selection']} | {rate} | {interval} |")
        out += ["",
                "| Model ID | Condition | Rep | Label | Evidence | Uncertainty |", "|---|---|---:|---|---|---|"]
        for key, a in sorted(adjudications.items()):
            clean = lambda s: s.replace("|", "\\|").replace("\n", " ")
            out.append(f"| {key[0]} | {key[1]} | {key[2]} | {a['label']} | {clean(a['evidence']) or '_(blank)_'} | {clean(a['uncertainty']) or '_(blank)_'} |")
        out.append("")
    else:
        out += ["## Human adjudication", "", "No valid adjudication rows supplied; recommendation accuracy and confidence intervals are not reported.", ""]
    out += evidence_summary(coded, {key for key, row in chosen.items() if row["valid"]})
    notes = hash_errors + issues
    out += ["## Data-quality notes", ""]
    if notes:
        out.extend(f"- {x}" for x in notes)
    else:
        out.append("- No parsing, hash, or adjudication issues found.")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", action="append", type=Path, help="JSONL log; repeatable (defaults to oss/flash/luna logs)")
    parser.add_argument("--design", type=Path, default=HERE / "design.json")
    parser.add_argument("--adjudications", type=Path, help="CSV with model,condition,repetition,label,evidence,uncertainty")
    parser.add_argument("--evidence", type=Path, help="CSV with six structured evidence fields")
    parser.add_argument("--output", "-o", type=Path, default=HERE / "summary.md")
    parser.add_argument("--expected-per-cell", type=int, help="defaults to design.json n_per_cell (20)")
    parser.add_argument("--require-complete", action="store_true",
                        help="exit nonzero unless every planned slot is valid and has a unique adjudication")
    args = parser.parse_args()
    design, expected_hash, initial_errors = load_design(args.design)
    expected_n = args.expected_per_cell or int(design.get("n_per_cell", 20))
    if expected_n < 1:
        parser.error("--expected-per-cell must be positive")
    defaults = [DATA / f"{name}.jsonl" for name in ("oss", "flash", "luna")]
    records = sorted((HERE / "records").glob("*.jsonl"))
    if any(path.name.startswith("ovh-gpt-oss-20b-") for path in records):
        defaults = [path for path in defaults if path.name != "oss.jsonl"]
    paths = args.input or [*filter(Path.is_file, defaults), *records]
    all_rows: list[dict[str, Any]] = []
    issues = list(initial_errors)
    for path in paths:
        rows, errs = read_jsonl(path, expected_hash, expected_n, design.get("prompts", {}))
        all_rows.extend(rows)
        issues.extend(errs)
    chosen, dupes, raw_counts = collapse(all_rows)
    adjudications, adj_issues = load_adjudications(args.adjudications, chosen)
    issues.extend(adj_issues)
    valid_keys = {key for key, row in chosen.items() if row["valid"]}
    coded, evidence_issues = read_evidence(args.evidence, valid_keys)
    issues.extend(evidence_issues)
    report = make_report(args.design, expected_hash, initial_errors, chosen, dupes, raw_counts, adjudications, issues[len(initial_errors):], expected_n, coded)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output} ({len(chosen)} unique model-condition-repetition cells; {sum(x['valid'] for x in chosen.values())} valid)")
    if args.require_complete:
        expected = len(MODELS) * len(CONDITIONS) * expected_n
        missing_evidence = args.evidence is not None and len(coded) != expected
        if issues or dupes["duplicate_valid_records"] or len(valid_keys) != expected or len(adjudications) != expected or missing_evidence:
            print("Completion audit failed: inspect coverage, scoring, duplicate records, and data-quality notes.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
