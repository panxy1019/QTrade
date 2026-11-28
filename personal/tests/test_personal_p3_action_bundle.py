"""Synthetic six-notice assembly and isolated evidence mutation regressions."""

from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest
from test_personal_cninfo_sources import query_bundle
from test_personal_observed_sources import historical_actions, write_json

from qtrade.research.personal.corporate_actions import ActionEvidence
from qtrade.research.personal.observed_sources import ObservedPublicationEvidence
from scripts import build_personal_p3_actions as builder


def publication(root, count, prefix):
    target = root / prefix
    target.mkdir()
    entries, pins, receipts = [], {}, []
    for index in range(count):
        seed = root / (prefix + "-seed-" + str(index))
        seed.mkdir()
        path, document, _, captured = query_bundle(seed)
        names = {name: f"{prefix}-{index}-{name}" for name in document["files"]}
        for old, name in names.items():
            (target / name).write_bytes((path.parent / old).read_bytes())
        for row in captured:
            row["path"] = names[row["path"]]
        receipts.extend(captured)
        entry = copy.deepcopy(document["entries"][0])
        entry["publication_id"] = prefix + "-publication-" + str(index)
        for field in ("index_source", "notice_source"):
            entry[field] = names[entry[field]]
            pins[entry[field]] = builder.pin(target / entry[field])
        entry["capture_receipt"] = prefix + "-captures.json"
        entries.append(entry)
    write_json(target / (prefix + "-captures.json"), receipts)
    pins[prefix + "-captures.json"] = builder.pin(target / (prefix + "-captures.json"))
    document.update(files=pins, entries=entries)
    write_json(target / "publication-evidence.json", document)
    evidence = ObservedPublicationEvidence(
        target, builder.pin(target / "publication-evidence.json")["sha256"]
    )
    return target, document, evidence


def terms(template, document, evidence, calendar, offset):
    result = {"events": [], "references": [], "distributions": []}
    for index, entry in enumerate(document["entries"]):
        event = copy.deepcopy(template["events"][0])
        event_id = entry["publication_id"] + "-cash"
        slot = offset + index * 3
        event.update(
            event_id=event_id,
            record_session=calendar[slot],
            ex_session=calendar[slot + 1],
            credit_session=calendar[slot + 1],
            source=entry["notice_source"],
            publication_id=entry["publication_id"],
            system_observed_at=evidence.entries[entry["publication_id"]].notice_observed_at,
        )
        reference = copy.deepcopy(template["references"][0])
        reference.update(
            reference_id=event_id + "-reference",
            event_ids=[event_id],
            source=entry["notice_source"],
        )
        result["events"].append(event)
        result["references"].append(reference)
    return result


@pytest.fixture
def bundle_request(tmp_path):
    template_root = tmp_path / "template"
    template_root.mkdir()
    _, template = historical_actions(template_root)
    calendar = [day.date().isoformat() for day in pd.bdate_range("2026-07-01", periods=25)]
    old_root = tmp_path / "parent-actions"
    old_root.mkdir()
    old_pub_root, old_pub, old_evidence = publication(old_root, 2, "parent")
    old_terms = terms(template, old_pub, old_evidence, calendar, 0)
    old = {
        **template,
        **old_terms,
        "files": {
            event["source"]: old_pub["files"][event["source"]] for event in old_terms["events"]
        },
        "publication_evidence": {
            "root": "parent",
            "sha256": builder.pin(old_pub_root / "publication-evidence.json")["sha256"],
        },
    }
    for name in old["files"]:
        (old_root / name).write_bytes((old_pub_root / name).read_bytes())
    write_json(old_root / "corporate-actions.json", old)
    new_pub_root, new_pub, new_evidence = publication(tmp_path, 4, "new")
    new_terms = terms(template, new_pub, new_evidence, calendar, 6)
    terms_path = tmp_path / "new-terms.json"
    write_json(terms_path, new_terms)
    calendar_path = tmp_path / "calendar.json"
    write_json(calendar_path, calendar)
    return {
        "schema_version": "qtrade.personal-p3-action-bundle-build.v1",
        "old_actions": {
            "root": str(old_root),
            "sha256": builder.pin(old_root / "corporate-actions.json")["sha256"],
        },
        "calendar": {"path": str(calendar_path), "sha256": builder.pin(calendar_path)["sha256"]},
        "additions": [
            {
                "terms": {"path": str(terms_path), "sha256": builder.pin(terms_path)["sha256"]},
                "publication": {
                    "root": str(new_pub_root),
                    "sha256": builder.pin(new_pub_root / "publication-evidence.json")["sha256"],
                },
            }
        ],
    }


def changed_terms(tmp_path, value, change):
    reference = value["additions"][0]["terms"]
    updated = builder.read(reference["path"], reference["sha256"])
    change(updated)
    path = tmp_path / "changed-terms.json"
    write_json(path, updated)
    reference.update(path=str(path), sha256=builder.pin(path)["sha256"])


def copied_publication(tmp_path, value):
    reference = value["additions"][0]["publication"]
    original = Path(reference["root"])
    target = tmp_path / "publication-input"
    target.mkdir()
    document = builder.read(original / "publication-evidence.json", reference["sha256"])
    for name, expected in document["files"].items():
        builder.copy_exact(original / name, target / name, expected)
    reference["root"] = str(target)
    return reference, target, document


def repin_publication(reference, root, document):
    path = root / "publication-evidence.json"
    write_json(path, document)
    reference["sha256"] = builder.pin(path)["sha256"]


def test_six_event_assembly_retains_parent_bytes_terms_and_clocks(tmp_path, bundle_request):
    output = tmp_path / "combined"
    receipt = builder.build(bundle_request, output)
    assert receipt["event_count"] == receipt["reference_count"] == 6
    assert receipt["publication_schema"] == "qtrade.personal-observed-publication.v2"
    before = builder.read(Path(bundle_request["old_actions"]["root"]) / "corporate-actions.json")
    after = builder.read(output / "corporate-actions.json")
    assert after["events"][:2] == before["events"]
    assert after["references"][:2] == before["references"]
    for name, expected in receipt["retained_file_pins"].items():
        assert builder.pin(output / name) == expected
    evidence = ActionEvidence(
        output, receipt["action_sha256"], builder.read(bundle_request["calendar"]["path"])
    )
    evidence.verify_unchanged()
    assert all(event.first_public_at is None for event in evidence.events)
    assert all(
        notice.historical_system_availability_proved is False
        for notice in evidence.publications.entries.values()
    )


def test_changed_system_clock_cannot_replace_actual_notice_capture(tmp_path, bundle_request):
    changed_terms(
        tmp_path,
        bundle_request,
        lambda value: value["events"][0].update(system_observed_at="2025-06-01T00:00:00+00:00"),
    )
    with pytest.raises(ValueError, match="PRESERVE_ACTUAL_OBSERVATION"):
        builder.build(bundle_request, tmp_path / "invalid")


def test_duplicate_parent_event_identity_is_rejected(tmp_path, bundle_request):
    parent = builder.read(Path(bundle_request["old_actions"]["root"]) / "corporate-actions.json")
    changed_terms(
        tmp_path,
        bundle_request,
        lambda value: value["events"][0].update(event_id=parent["events"][0]["event_id"]),
    )
    with pytest.raises(ValueError, match="ACTION_DUPLICATE_EVENT"):
        builder.build(bundle_request, tmp_path / "invalid")


def test_query_evidence_cannot_switch_to_issuer_method(tmp_path, bundle_request):
    reference, root, document = copied_publication(tmp_path, bundle_request)
    document["entries"][0]["method"] = "ISSUER_INDEX_DATED_LINK_RETROSPECTIVE_ATTRIBUTION"
    repin_publication(reference, root, document)
    with pytest.raises(ValueError, match="OBSERVED_PUBLICATION_ENTRY"):
        builder.build(bundle_request, tmp_path / "invalid")


def test_capture_path_mutation_cannot_rebind_a_different_notice(tmp_path, bundle_request):
    reference, root, document = copied_publication(tmp_path, bundle_request)
    name = document["entries"][0]["capture_receipt"]
    rows = builder.read(root / name)
    rows[0]["path"] = "unbound-query.json"
    write_json(root / name, rows)
    document["files"][name] = builder.pin(root / name)
    repin_publication(reference, root, document)
    with pytest.raises(ValueError, match="OBSERVED_CAPTURE_RECEIPT_BINDING"):
        builder.build(bundle_request, tmp_path / "invalid")


def test_conflicting_original_filename_cannot_overwrite_parent_capture(tmp_path, bundle_request):
    reference, root, document = copied_publication(tmp_path, bundle_request)
    old = builder.read(Path(bundle_request["old_actions"]["root"]) / "corporate-actions.json")
    parent_root = Path(bundle_request["old_actions"]["root"]) / old["publication_evidence"]["root"]
    parent = builder.read(parent_root / "publication-evidence.json")
    name = parent["entries"][0]["capture_receipt"]
    old_name = document["entries"][0]["capture_receipt"]
    (root / name).write_bytes((root / old_name).read_bytes())
    document["files"][name] = document["files"].pop(old_name)
    for entry in document["entries"]:
        entry["capture_receipt"] = name
    repin_publication(reference, root, document)
    with pytest.raises(ValueError, match="NAME_COLLISION"):
        builder.build(bundle_request, tmp_path / "invalid")


def test_existing_output_is_preserved(tmp_path, bundle_request):
    output = tmp_path / "retained"
    output.mkdir()
    marker = output / "retained.txt"
    marker.write_bytes(b"RETAINED")
    with pytest.raises(ValueError, match="NEW_OUTPUT_REQUIRED"):
        builder.build(bundle_request, output)
    assert marker.read_bytes() == b"RETAINED"
