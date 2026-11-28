"""Import completed raw Codex subagent trial files into the study JSONL."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("slots", nargs="+", help="Verified completed slots, such as P0-02")
    args = parser.parse_args()
    design = json.loads((here / "design.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((here / "materials.txt").read_bytes()).hexdigest()
    if digest != design["sha256"]:
        parser.error("materials.txt differs from the frozen design")
    if len(args.slots) != len(set(args.slots)):
        parser.error("duplicate requested slot")

    prior = {}
    original = b""
    if args.output.exists():
        original = args.output.read_bytes()
        for line in original.decode("utf-8-sig").splitlines():
            row = json.loads(line)
            if row.get("valid") is True:
                key = (row["condition"], row["repetition"])
                if key in prior:
                    parser.error(f"duplicate valid record: {key}")
                prior[key] = row

    new = []
    for slot in args.slots:
        match = re.fullmatch(r"(P[0-3])-(\d{2})", slot)
        if match is None:
            parser.error(f"invalid slot {slot}")
        condition = match[1]
        repetition = int(match[2])
        if not 1 <= repetition <= design["n_per_cell"]:
            parser.error(f"repetition outside design: {slot}")
        source = args.trials / f"{slot}.txt"
        raw_bytes = source.read_bytes()
        answer = raw_bytes.decode("utf-8-sig").rstrip("\r\n")
        if not answer.strip():
            parser.error(f"empty response for {slot}")
        key = (condition, repetition)
        if key in prior:
            if prior[key].get("response") != answer:
                parser.error(f"conflicting response for {slot}")
            continue
        new.append({
            "model": "gpt-5.6-luna",
            "model_identity": "explicit Codex subagent model selection",
            "execution_route": "codex_subagent",
            "reasoning_effort": "low",
            "fresh_context": True,
            "agent": f"hanadi_luna_{condition.lower()}_r{repetition:02}",
            "condition": condition,
            "repetition": repetition,
            "source_sha256": digest,
            "prompt": design["prompts"][condition],
            "response_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "valid": True,
            "response": answer,
        })
    if new:
        if original and not original.endswith(b"\n"):
            original += b"\n"
        encoded = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in new).encode("utf-8")
        temp = args.output.with_suffix(args.output.suffix + ".tmp")
        with temp.open("wb") as out:
            out.write(original)
            out.write(encoded)
        os.replace(temp, args.output)
    print(f"Imported {len(new)} unique Luna responses.")


if __name__ == "__main__":
    main()
