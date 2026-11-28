#!/usr/bin/env python3
"""Reproducible, resumable FreeLLMAPI runner for the synthetic study inputs.

The router must already be running locally. Supply its API token through the
FREELLMAPI_TOKEN environment variable; this program never reads router state.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib import error, request
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
SETTINGS = {
    "temperature": 0.2,
    "max_tokens": 8192,
    "reasoning_effort": "low",
    "stream": False,
}
TOKEN_ENV = "FREELLMAPI_TOKEN"


def load_inputs():
    design = json.loads((HERE / "design.json").read_text(encoding="utf-8"))
    document_bytes = (HERE / "materials.txt").read_bytes()
    digest = hashlib.sha256(document_bytes).hexdigest()
    if digest != design.get("sha256"):
        raise ValueError("materials.txt does not match design.json SHA-256")
    document = document_bytes.decode("utf-8-sig")
    prompts = design.get("prompts")
    if not isinstance(prompts, dict) or len(prompts) != 4:
        raise ValueError("design.json must contain exactly four prompts")
    if design.get("n_per_cell") != 20:
        raise ValueError("design.json must specify 20 repetitions per prompt")
    return design, document, digest


def validate_loopback_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    if parts.scheme != "http" or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("router URL must be plain HTTP without credentials, query, or fragment")
    if parts.path not in ("", "/") or not parts.hostname:
        raise ValueError("router URL must be an origin such as http://127.0.0.1:31415")
    host = parts.hostname.lower()
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback:
        raise ValueError("router URL must use a loopback host")
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError("router URL has an invalid port") from exc
    if port is None:
        raise ValueError("router URL must include the local router port")
    return base_url.rstrip("/") + "/v1/chat/completions"


def validate_route(route: str, expected_model: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9._-]+:[A-Za-z0-9._/-]+", route):
        raise ValueError("route must use provider:model form")
    provider, model = route.split(":", 1)
    if expected_model != f"{provider}/{model}":
        raise ValueError("expected model must match provider/model for the pinned route")


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    if not value:
        return None
    now = time.time() if now is None else now
    try:
        seconds = float(value.strip())
        if seconds >= 0:
            return now + seconds
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(value)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(now, parsed.timestamp())
    except (TypeError, ValueError, OverflowError):
        return None


def read_log(path: Path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}; preserve and repair the log before resuming") from exc
    return rows


def append_row(path: Path, row: dict) -> None:
    encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def route_log_path(route: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", route).strip(".-")
    suffix = hashlib.sha256(route.encode("utf-8")).hexdigest()[:8]
    return HERE / "records" / f"{slug}-{suffix}.jsonl"


def retry_is_deferred(route: str, rows: list[dict]) -> bool:
    retry_until = max((float(r.get("retry_after_until", 0) or 0) for r in rows), default=0)
    if retry_until <= time.time():
        return False
    retry_time = datetime.fromtimestamp(retry_until, tz=timezone.utc).astimezone()
    print(f"{route} deferred until {retry_time.isoformat(timespec='seconds')} (Retry-After).", flush=True)
    return True


def request_once(uri, token, route, expected_model, prompt_id, prompt, repetition,
                 document, digest, timeout):
    row = {
        "route": route,
        "expected_model": expected_model,
        "prompt": prompt_id,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "repetition": repetition,
        "documents_sha256": digest,
        "settings": SETTINGS,
        "valid": False,
        "started_at": time.time(),
    }
    body = json.dumps({
        **SETTINGS,
        "model": route,
        "messages": [{"role": "user", "content": document + "\n\n" + prompt}],
    }, ensure_ascii=False).encode("utf-8")
    req = request.Request(uri, data=body, method="POST", headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
    })
    try:
        with request.urlopen(req, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            row.update(
                status=response.status,
                routed_via=response.headers.get("X-Routed-Via"),
                cache=response.headers.get("X-FreeLLM-Cache"),
                compression=response.headers.get("X-FreeLLM-Compress"),
                raw_response=raw,
            )
        payload = json.loads(raw)
        choice = payload["choices"][0]
        message = choice["message"]
        answer = message.get("content") or ""
        row.update(answer=answer, finish_reason=choice.get("finish_reason"), usage=payload.get("usage"))
        row["valid"] = (
            row["status"] == 200
            and row["routed_via"] == expected_model
            and row["cache"] in (None, "OFF")
            and (row["compression"] or "").lower().startswith("off;")
            and row["finish_reason"] == "stop"
            and bool(answer.strip())
        )
        if not row["valid"]:
            row["error"] = "response_validation_failed"
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        row.update(status=exc.code, raw_response=raw)
        retry_after = exc.headers.get("Retry-After")
        row["retry_after"] = retry_after
        row["retry_after_until"] = parse_retry_after(retry_after)
        try:
            details = json.loads(raw).get("error", {})
            row["error_type"] = details.get("type")
            row["error_code"] = details.get("code")
        except (ValueError, AttributeError):
            row["error"] = "http_error"
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        # Exception strings can contain request details; keep only the type.
        row["error"] = type(exc).__name__
        row.setdefault("raw_response", None)
    row["finished_at"] = time.time()
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", action="append", required=True,
                        help="pinned FreeLLMAPI route, e.g. ovh:gpt-oss-20b; repeat for separate route logs")
    parser.add_argument("--expected-model", action="append", required=True,
                        help="expected X-Routed-Via value, one per --route, e.g. ovh/gpt-oss-20b")
    parser.add_argument("--base-url", default="http://127.0.0.1:31415",
                        help="loopback FreeLLMAPI URL (default: %(default)s)")
    parser.add_argument("--gap", type=float, default=35,
                        help="minimum seconds between calls in a route log (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=180,
                        help="per-request timeout in seconds (default: %(default)s)")
    parser.add_argument("--max-consecutive-failures", type=int, default=3)
    args = parser.parse_args(argv)
    if len(args.route) != len(args.expected_model):
        parser.error("provide exactly one --expected-model for each --route")
    if args.gap < 0 or args.timeout <= 0 or args.max_consecutive_failures < 1:
        parser.error("gap must be nonnegative, timeout and failure limit must be positive")
    token = os.environ.get(TOKEN_ENV)
    if not token:
        parser.error(f"set {TOKEN_ENV} in the local environment; the token is never read from files")
    try:
        uri = validate_loopback_url(args.base_url)
        design, document, digest = load_inputs()
        for route, expected in zip(args.route, args.expected_model):
            validate_route(route, expected)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    failed = False
    for route, expected_model in zip(args.route, args.expected_model):
        path = route_log_path(route)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = read_log(path)
        for prior in rows:
            if prior.get("route") != route or prior.get("documents_sha256") != digest:
                raise ValueError(f"log identity mismatch in {path}; use a fresh records directory")
        completed = {(r.get("prompt"), r.get("repetition")) for r in rows if r.get("valid") is True}
        if retry_is_deferred(route, rows):
            failed = True
            continue
        route_failed = False
        consecutive_failures = 0
        last_request_finished = None
        for repetition in range(1, design["n_per_cell"] + 1):
            for prompt_id, prompt in design["prompts"].items():
                slot = (prompt_id, repetition)
                if slot in completed:
                    continue
                if last_request_finished is not None:
                    time.sleep(max(0, args.gap - (time.time() - last_request_finished)))
                row = request_once(uri, token, route, expected_model, prompt_id, prompt,
                                   repetition, document, digest, args.timeout)
                append_row(path, row)
                rows.append(row)
                last_request_finished = row["finished_at"]
                print(route, prompt_id, repetition, row.get("status"), row["valid"],
                      row.get("error", row.get("error_code", "")), flush=True)
                if row["valid"]:
                    completed.add(slot)
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                if retry_is_deferred(route, [row]):
                    route_failed = True
                    break
                if consecutive_failures >= args.max_consecutive_failures:
                    print(f"Stopping {route}: consecutive failure limit reached; log is resumable.", file=sys.stderr)
                    route_failed = True
                    break
            if route_failed:
                break
        failed = failed or route_failed
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
