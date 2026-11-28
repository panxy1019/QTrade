"""Combine independently validated action/publication evidence in a new root.

This operator reuses ActionEvidence v4 and ObservedPublicationEvidence v1/v2.
It preserves input source and capture bytes. Input publication versions must
match the existing reader's single-version document contract.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.fees import require
from qtrade.research.personal.observed_sources import MODE, ObservedPublicationEvidence


def pin(path):
    raw = Path(path).read_bytes()
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def read(path, expected=None):
    path = Path(path)
    if expected is not None:
        require(pin(path)["sha256"] == expected, "ACTION_BUILD_INPUT_PIN")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def relative(root, name):
    value = PurePosixPath(name)
    require(
        not value.is_absolute() and ".." not in value.parts and "\\" not in name,
        "ACTION_BUILD_RELATIVE_PATH",
    )
    path = root.joinpath(*value.parts)
    require(path.resolve().is_relative_to(root.resolve()), "ACTION_BUILD_PATH_ESCAPE")
    return path


def copy_exact(source, target, expected):
    source, target = Path(source), Path(target)
    require(
        source.is_file() and not source.is_symlink() and pin(source) == expected,
        "ACTION_BUILD_SOURCE_PIN",
    )
    raw = source.read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        require(target.is_file() and target.read_bytes() == raw, "ACTION_BUILD_NAME_COLLISION")
    else:
        with target.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    require(pin(target) == expected and pin(source) == expected, "ACTION_BUILD_COPY_CHANGED")


def build(request, destination):
    require(os.environ.get("LIVE_TRADING_ENABLED", "false").lower() == "false", "LIVE_FALSE")
    require(
        request["schema_version"] == "qtrade.personal-p3-action-bundle-build.v1",
        "ACTION_BUILD_SCHEMA",
    )
    calendar_ref = request["calendar"]
    sessions = read(calendar_ref["path"], calendar_ref["sha256"])
    require(
        type(sessions) is list and bool(sessions) and sessions == sorted(set(sessions)),
        "ACTION_BUILD_EXPLICIT_CALENDAR",
    )
    old_ref = request["old_actions"]
    old_root = Path(old_ref["root"]).resolve()
    old = ActionEvidence(old_root, old_ref["sha256"], sessions)
    body = read(old.path, old_ref["sha256"])
    require(
        body["schema_version"] == "qtrade.personal-corporate-actions.v4"
        and body["purpose"] == MODE,
        "ACTION_BUILD_OLD_V4_REQUIRED",
    )
    old_publication_root = old_root / body["publication_evidence"]["root"]
    old_publication = read(
        old_publication_root / "publication-evidence.json", body["publication_evidence"]["sha256"]
    )
    merged = copy.deepcopy(body)
    publications = copy.deepcopy(old_publication)
    destination = Path(destination).resolve()
    require(not destination.exists(), "ACTION_BUILD_NEW_OUTPUT_REQUIRED")
    inputs = [
        old_root,
        *[Path(item["publication"]["root"]).resolve() for item in request["additions"]],
    ]
    require(
        all(
            not destination.is_relative_to(path) and not path.is_relative_to(destination)
            for path in inputs
        ),
        "ACTION_BUILD_OUTPUT_DISJOINT",
    )
    temporary = destination.with_name(".building-" + destination.name + "-" + uuid4().hex)
    temporary.mkdir(parents=True)
    publication_root = temporary / "publication"
    retained = {}

    def retain(source, name, expected):
        copy_exact(source, relative(temporary, name), expected)
        retained[name] = expected

    for name, expected in old.files.items():
        retain(relative(old_root, name), name, expected)
    for name, expected in old_publication["files"].items():
        retain(relative(old_publication_root, name), "publication/" + name, expected)
    retain(old.path, "original-inputs/parent-corporate-actions.json", pin(old.path))
    old_pub_path = old_publication_root / "publication-evidence.json"
    retain(old_pub_path, "original-inputs/parent-publication-evidence.json", pin(old_pub_path))
    seen_publications = {entry["publication_id"] for entry in publications["entries"]}
    additions_receipt = []
    for index, addition in enumerate(request["additions"]):
        reference = addition["publication"]
        source_root = Path(reference["root"]).resolve()
        evidence = ObservedPublicationEvidence(source_root, reference["sha256"])
        document_path = source_root / "publication-evidence.json"
        document = read(document_path, reference["sha256"])
        require(
            document["schema_version"] == publications["schema_version"],
            "ACTION_BUILD_PUBLICATION_VERSIONS_DIFFER",
        )
        terms_ref = addition["terms"]
        terms_path = Path(terms_ref["path"])
        terms = read(terms_path, terms_ref["sha256"])
        require(
            all(type(terms.get(key)) is list for key in ("events", "references", "distributions")),
            "ACTION_BUILD_TERMS_LISTS",
        )
        for entry in document["entries"]:
            require(
                entry["publication_id"] not in seen_publications,
                "ACTION_BUILD_DUPLICATE_PUBLICATION",
            )
            seen_publications.add(entry["publication_id"])
            publications["entries"].append(copy.deepcopy(entry))
        for name, expected in document["files"].items():
            if name in publications["files"]:
                require(publications["files"][name] == expected, "ACTION_BUILD_NAME_COLLISION")
            retain(relative(source_root, name), "publication/" + name, expected)
            publications["files"][name] = expected
        entries = {entry["publication_id"]: entry for entry in document["entries"]}
        for event in terms["events"]:
            require(event["publication_id"] in evidence.entries, "ACTION_BUILD_EVENT_PUBLICATION")
            observed = evidence.entries[event["publication_id"]]
            require(
                event["system_observed_at"] == observed.notice_observed_at
                and event["first_public_at"] is event["vendor_published_at"] is None,
                "ACTION_BUILD_PRESERVE_ACTUAL_OBSERVATION",
            )
            notice = entries[event["publication_id"]]["notice_source"]
            expected = document["files"][notice]
            if event["source"] in merged["files"]:
                require(merged["files"][event["source"]] == expected, "ACTION_BUILD_NAME_COLLISION")
            retain(relative(source_root, notice), event["source"], expected)
            merged["files"][event["source"]] = expected
        for key in ("events", "references", "distributions"):
            merged[key].extend(copy.deepcopy(terms[key]))
        retain(
            document_path,
            f"original-inputs/addition-{index}-publication-evidence.json",
            pin(document_path),
        )
        retain(terms_path, f"original-inputs/addition-{index}-terms.json", pin(terms_path))
        if addition.get("source_terms"):
            proof = addition["source_terms"]
            proof_path = Path(proof["path"])
            read(proof_path, proof["sha256"])
            retain(
                proof_path, f"original-inputs/addition-{index}-source-terms.json", pin(proof_path)
            )
        evidence.verify_unchanged()
        additions_receipt.append(
            {
                "publication_sha256": reference["sha256"],
                "terms_sha256": terms_ref["sha256"],
                "event_ids": [event["event_id"] for event in terms["events"]],
            }
        )
    write(publication_root / "publication-evidence.json", publications)
    publication_pin = pin(publication_root / "publication-evidence.json")["sha256"]
    merged["publication_evidence"] = {"root": "publication", "sha256": publication_pin}
    write(temporary / "corporate-actions.json", merged)
    action_pin = pin(temporary / "corporate-actions.json")["sha256"]
    combined = ActionEvidence(temporary, action_pin, sessions)
    require(
        merged["events"][: len(body["events"])] == body["events"]
        and merged["references"][: len(body["references"])] == body["references"]
        and merged["distributions"][: len(body["distributions"])] == body["distributions"],
        "ACTION_BUILD_PARENT_TERMS_CHANGED",
    )
    old.verify_unchanged()
    combined.verify_unchanged()
    receipt = {
        "schema_version": "qtrade.personal-p3-action-bundle-build-receipt.v1",
        "generated_at": datetime.now(UTC).isoformat(),
        "action_sha256": action_pin,
        "publication_sha256": publication_pin,
        "publication_schema": publications["schema_version"],
        "parent_action_sha256": old_ref["sha256"],
        "retained_file_pins": retained,
        "parent_event_ids": [event["event_id"] for event in body["events"]],
        "additions": additions_receipt,
        "event_count": len(combined.events),
        "reference_count": len(combined.references),
        "parent_terms_and_system_clocks_preserved": True,
        "historical_system_availability_proved": False,
        "historical_pit_certified": False,
        "tax_policy": merged["tax_policy"],
        "live_trading_enabled": False,
    }
    write(temporary / "build-receipt.json", receipt)
    temporary.rename(destination)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--request-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = build(read(args.request, args.request_sha256), args.output)
    print(
        json.dumps(
            {
                key: receipt[key]
                for key in ("action_sha256", "publication_sha256", "event_count", "reference_count")
            }
        )
    )


if __name__ == "__main__":
    main()
