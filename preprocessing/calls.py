"""Export causal completed-trace call statistics; no outcome labels are read."""

import csv
import io
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass

PREFIX = {"ob": "RE2-OB", "tt": "RE2-TT"}


@dataclass(frozen=True, slots=True)
class Span:
    sid: str
    parent: str
    service: str
    operation: str
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration


def normalize_service(name: str) -> str:
    name = name.strip()
    return "frontendservice" if name in {"frontend", "frontend-external"} else name


def is_entry(span: Span, dataset: str) -> bool:
    """Entry-span policy used by the RE2 labels."""
    parent = (span.parent or "").strip().lower()
    parent_blank = not parent or parent in {"nan", "none", "null"}
    if dataset == "ob":
        return span.service == "frontendservice" and span.operation == "frontend"
    return parent_blank and span.operation.startswith(
        ("GET ", "POST ", "PUT ", "DELETE ", "PATCH ")
    )


def _case_members(zf: zipfile.ZipFile, dataset: str) -> list[str]:
    prefix = PREFIX[dataset] + "/"
    members = []
    for name in zf.namelist():
        if name.endswith("/traces.csv") and name.startswith(prefix):
            members.append(name[len(prefix) : -len("/traces.csv")])
    return sorted(members)


def _case_id(dataset: str, member: str) -> str:
    return f"{PREFIX[dataset]}_{member.replace('/', '_')}"


def completed_calls(spans, dataset):
    """Return entry-reachable cross-service calls, conservatively available together.

    No serial decomposition or physical waiting attribution is assumed. Invalid
    IDs, ambiguous entries and disconnected fragments are never guessed into place.
    """
    by_id = {s.sid: s for s in spans}
    if not spans or len(by_id) != len(spans):
        return None
    entries = [s for s in spans if s.parent not in by_id and is_entry(s, dataset)]
    if len(entries) != 1:
        return None
    children = defaultdict(list)
    for s in spans:
        children[s.parent].append(s.sid)
    seen, stack = set(), [entries[0].sid]
    while stack:
        sid = stack.pop()
        if sid in seen:
            return None
        seen.add(sid)
        stack.extend(children[sid])
    # Whole recorded trace completion; bucket is usable only at its end.
    minute = int(max(s.end for s in spans) // 60_000_000) * 60
    calls = [
        (by_id[s.parent].service, s.service, s.operation, s.duration / 1000.0)
        for s in spans
        if s.sid in seen and s.parent in seen and by_id[s.parent].service != s.service
    ]
    return minute, calls, len(spans) - len(seen)


def build_case(archive, member, dataset):
    grouped, audit = defaultdict(list), Counter()
    with archive.open(f"RE2-{dataset.upper()}/{member}/traces.csv") as raw:
        for r in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
            audit["raw_rows"] += 1
            try:
                start, duration = float(r["startTime"]), float(r["duration"])
                if (
                    not math.isfinite(start)
                    or not math.isfinite(duration)
                    or duration < 0
                ):
                    raise ValueError()
            except (ValueError, TypeError):
                audit["invalid_time_rows"] += 1
                continue
            grouped[r["traceID"]].append(
                Span(
                    r["spanID"],
                    r["parentSpanID"],
                    normalize_service(r["serviceName"]),
                    r["operationName"],
                    start,
                    duration,
                )
            )
    buckets = defaultdict(list)
    for spans in grouped.values():
        result = completed_calls(spans, dataset)
        if result is None:
            audit["rejected_requests"] += 1
            continue
        audit["accepted_requests"] += 1
        minute, calls, omitted = result
        audit["outside_entry_spans"] += omitted
        for caller, callee, operation, duration in calls:
            buckets[minute, caller, callee, operation].append(duration)
    # Export raw statistics so pooled controls can use exactly the same calls.
    rows = []
    for (minute, caller, callee, operation), values in sorted(buckets.items()):
        ordered = sorted(values)
        rows.append(
            [
                minute,
                caller,
                callee,
                operation,
                len(values),
                sum(values),
                ordered[math.ceil(0.95 * len(values)) - 1],
                ordered[-1],
            ]
        )
    return {"case": _case_id(dataset, member), "rows": rows, "audit": dict(audit)}
