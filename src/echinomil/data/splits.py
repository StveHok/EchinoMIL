"""Leakage-free patient-grouped 5-fold outer CV and inner validation split generator."""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from echinomil.utils import label_to_name, parse_label


SPLIT_COLUMNS = (
    "outer_fold",
    "patient_id",
    "split",
    "label",
    "acquisition_batch",
    "n_frames",
    "n_accessions",
    "leakage_component_id",
)


class DisjointSet:
    """Union-find structure keeping shared-accession patients in indivisible units."""

    def __init__(self, items: Sequence[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, first: str, second: str) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root != second_root:
            self.parent[max(first_root, second_root)] = min(first_root, second_root)


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def build_patient_entities(
    manifest_rows: Sequence[dict[str, Any]],
    *,
    patient_col: str = "patient_id",
    label_col: str = "label",
    accession_col: str = "accession_id",
    batch_col: str = "acquisition_batch",
) -> dict[str, dict[str, Any]]:
    """Aggregate frame-level manifest rows into patient-level entity records."""
    entities: dict[str, dict[str, Any]] = {}
    for row in manifest_rows:
        patient_id = _clean(row.get(patient_col)) or _clean(row.get("group_id"))
        raw_label = _clean(row.get(label_col))
        accession_id = _clean(row.get(accession_col))
        batch = _clean(row.get(batch_col)) or _clean(row.get("cohort")) or "default"

        if not patient_id:
            raise ValueError(f"Manifest row is missing required patient identifier ({patient_col}).")
        label_name = label_to_name(parse_label(raw_label))

        entity = entities.setdefault(
            patient_id,
            {
                "patient_id": patient_id,
                "label": label_name,
                "n_frames": 0,
                "accession_ids": set(),
                "batches": set(),
            },
        )
        if entity["label"] != label_name:
            raise ValueError(f"Mixed labels within patient {patient_id}: {entity['label']} vs {label_name}")
        entity["n_frames"] += 1
        if accession_id:
            entity["accession_ids"].add(accession_id)
        entity["batches"].add(batch)

    for entity in entities.values():
        batches = entity.pop("batches") - {"unknown", ""}
        if len(batches) > 1:
            entity["acquisition_batch"] = "mixed"
        elif batches:
            entity["acquisition_batch"] = next(iter(batches))
        else:
            entity["acquisition_batch"] = "default"
        entity["n_accessions"] = len(entity["accession_ids"])
    return entities


def build_leakage_units(entities: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Group patients sharing any accession ID into indivisible leakage-free units."""
    disjoint_set = DisjointSet(sorted(entities))
    patients_by_accession: dict[str, list[str]] = defaultdict(list)
    for patient_id, entity in entities.items():
        for accession_id in entity["accession_ids"]:
            patients_by_accession[accession_id].append(patient_id)

    for member_ids in patients_by_accession.values():
        ordered = sorted(member_ids)
        for pid in ordered[1:]:
            disjoint_set.union(ordered[0], pid)

    members_by_root: dict[str, list[str]] = defaultdict(list)
    for patient_id in sorted(entities):
        members_by_root[disjoint_set.find(patient_id)].append(patient_id)

    units: list[dict[str, Any]] = []
    for component_index, member_ids in enumerate(sorted(members_by_root.values()), start=1):
        labels = {entities[pid]["label"] for pid in member_ids}
        if len(labels) != 1:
            raise ValueError(f"Mixed labels within shared-accession unit: {'|'.join(member_ids)}")
        batches = {entities[pid]["acquisition_batch"] for pid in member_ids} - {"unknown", ""}
        if len(batches) > 1 or "mixed" in batches:
            batch = "mixed"
        elif batches:
            batch = next(iter(batches))
        else:
            batch = "default"
        units.append({
            "unit_id": f"LC{component_index:04d}",
            "patient_ids": member_ids,
            "label": next(iter(labels)),
            "acquisition_batch": batch,
            "n_patients": len(member_ids),
            "n_frames": sum(entities[pid]["n_frames"] for pid in member_ids),
        })
    return units


def assign_outer_folds(
    units: Sequence[dict[str, Any]],
    num_folds: int = 5,
    seed: int = 44,
) -> dict[str, int]:
    """Assign leakage units to outer CV folds stratified by (label, acquisition_batch).

    Balances patient counts and frame counts across folds within each stratum
    and globally.
    """
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2.")
    rng = random.Random(int(seed))
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        by_stratum[(unit["label"], unit["acquisition_batch"])].append(unit)

    assignment: dict[str, int] = {}
    total_patients = [0] * num_folds
    total_frames = [0] * num_folds

    for stratum in sorted(by_stratum):
        items = sorted(by_stratum[stratum], key=lambda u: u["unit_id"])
        rng.shuffle(items)
        items.sort(key=lambda u: (u["n_frames"], u["n_patients"]), reverse=True)
        stratum_patients = [0] * num_folds
        stratum_frames = [0] * num_folds
        for unit in items:
            target = min(
                range(num_folds),
                key=lambda fold_id: (
                    stratum_patients[fold_id],
                    stratum_frames[fold_id],
                    total_patients[fold_id],
                    total_frames[fold_id],
                    fold_id,
                ),
            )
            assignment[unit["unit_id"]] = target
            stratum_patients[target] += unit["n_patients"]
            stratum_frames[target] += unit["n_frames"]
            total_patients[target] += unit["n_patients"]
            total_frames[target] += unit["n_frames"]
    return assignment


def select_inner_val_units(
    units: Sequence[dict[str, Any]],
    outer_assignment: dict[str, int],
    fold_id: int,
    inner_val_ratio: float = 0.15,
    seed: int = 44,
) -> set[str]:
    """Select inner validation units from the outer training pool for a given fold."""
    if not 0.0 < inner_val_ratio < 1.0:
        raise ValueError("inner_val_ratio must lie strictly between 0 and 1.")
    rng = random.Random(int(seed) + int(fold_id))
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        if outer_assignment[unit["unit_id"]] != fold_id:
            by_stratum[(unit["label"], unit["acquisition_batch"])].append(unit)

    val_units: set[str] = set()
    for stratum in sorted(by_stratum):
        items = sorted(by_stratum[stratum], key=lambda u: u["unit_id"])
        if len(items) < 2:
            continue
        rng.shuffle(items)
        desired_count = max(1, min(len(items) - 1, round(len(items) * inner_val_ratio)))
        target_frames = sum(u["n_frames"] for u in items) * inner_val_ratio
        selected: list[dict[str, Any]] = []
        selected_frames = 0
        remaining = list(items)
        while len(selected) < desired_count:
            best_index = min(
                range(len(remaining)),
                key=lambda idx: (
                    abs(selected_frames + remaining[idx]["n_frames"] - target_frames),
                    idx,
                ),
            )
            chosen = remaining.pop(best_index)
            selected.append(chosen)
            selected_frames += chosen["n_frames"]
        val_units.update(u["unit_id"] for u in selected)
    return val_units


def validate_cv_splits(
    split_rows: Sequence[dict[str, Any]],
    entities: dict[str, dict[str, Any]],
    num_folds: int,
) -> None:
    """Assert completeness and zero patient/shared-accession leakage across all folds."""
    by_fold: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in split_rows:
        by_fold[int(row["outer_fold"])].append(row)
        by_patient[str(row["patient_id"])].append(row)

    if set(by_fold) != set(range(num_folds)):
        raise ValueError("Split table does not cover all outer folds.")
    if set(by_patient) != set(entities):
        raise ValueError("Split table patient set differs from manifest.")
    for patient_id, rows in by_patient.items():
        if len(rows) != num_folds or sum(r["split"] == "test" for r in rows) != 1:
            raise ValueError(f"Patient {patient_id} does not appear in test exactly once across folds.")
    for fold_id, rows in by_fold.items():
        if len(rows) != len(entities):
            raise ValueError(f"Outer fold {fold_id} has incomplete patient assignments.")
        splits_by_component: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            splits_by_component[str(row["leakage_component_id"])].add(str(row["split"]))
        leaking = [cid for cid, sp in splits_by_component.items() if len(sp) > 1]
        if leaking:
            raise ValueError(f"Leakage component crosses train/val/test in fold {fold_id}: {leaking[0]}")


def generate_cv_splits(
    manifest_rows: Sequence[dict[str, Any]],
    *,
    num_folds: int = 5,
    inner_val_ratio: float = 0.15,
    seed: int = 44,
    patient_col: str = "patient_id",
    label_col: str = "label",
    accession_col: str = "accession_id",
    batch_col: str = "acquisition_batch",
) -> list[dict[str, Any]]:
    """Generate a leakage-free patient-grouped long-format CV split table."""
    entities = build_patient_entities(
        manifest_rows,
        patient_col=patient_col,
        label_col=label_col,
        accession_col=accession_col,
        batch_col=batch_col,
    )
    units = build_leakage_units(entities)
    outer_assignment = assign_outer_folds(units, num_folds=num_folds, seed=seed)
    unit_by_patient = {
        pid: unit
        for unit in units
        for pid in unit["patient_ids"]
    }

    output_rows: list[dict[str, Any]] = []
    for fold_id in range(num_folds):
        val_units = select_inner_val_units(
            units,
            outer_assignment,
            fold_id,
            inner_val_ratio=inner_val_ratio,
            seed=seed,
        )
        for patient_id in sorted(entities):
            entity = entities[patient_id]
            unit = unit_by_patient[patient_id]
            if outer_assignment[unit["unit_id"]] == fold_id:
                split = "test"
            elif unit["unit_id"] in val_units:
                split = "val"
            else:
                split = "train"
            output_rows.append({
                "outer_fold": str(fold_id),
                "patient_id": patient_id,
                "split": split,
                "label": entity["label"],
                "acquisition_batch": entity["acquisition_batch"],
                "n_frames": str(entity["n_frames"]),
                "n_accessions": str(entity["n_accessions"]),
                "leakage_component_id": unit["unit_id"],
            })

    validate_cv_splits(output_rows, entities, num_folds)
    return output_rows


def write_splits_csv(path: str | Path, split_rows: Sequence[dict[str, Any]]) -> Path:
    """Write split table rows to UTF-8 CSV (no BOM)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: row.get(k, "") for k in SPLIT_COLUMNS} for row in split_rows)
    return target


def read_splits_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a long-format CV split table CSV."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_fold_assignments(
    split_csv: str | Path,
    *,
    num_folds: int | None = None,
) -> dict[int, dict[str, str]]:
    """Load and validate ``{fold_id: {patient_id: split}}`` from a split CSV."""
    rows = read_splits_csv(split_csv)
    if not rows:
        raise ValueError(f"Split CSV is empty: {split_csv}")

    assignments: dict[int, dict[str, str]] = defaultdict(dict)
    components_by_fold: dict[int, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    test_count_by_patient: Counter[str] = Counter()

    for row in rows:
        fold_id = int(row["outer_fold"])
        patient_id = _clean(row.get("patient_id") or row.get("entity_id"))
        split = _clean(row.get("split")).lower()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split {split!r} for patient {patient_id} in fold {fold_id}")
        if patient_id in assignments[fold_id]:
            raise ValueError(f"Duplicate assignment for patient {patient_id} in fold {fold_id}")
        assignments[fold_id][patient_id] = split
        comp_id = _clean(row.get("leakage_component_id")) or patient_id
        components_by_fold[fold_id][comp_id].add(split)
        if split == "test":
            test_count_by_patient[patient_id] += 1

    fold_ids = sorted(assignments)
    if num_folds is not None and fold_ids != list(range(num_folds)):
        raise ValueError(f"Expected folds 0..{num_folds - 1}, got {fold_ids}")

    all_patients = set(assignments[fold_ids[0]])
    for fold_id in fold_ids:
        if set(assignments[fold_id]) != all_patients:
            raise ValueError(f"Inconsistent patient set in fold {fold_id}")
        leaking = [cid for cid, sp in components_by_fold[fold_id].items() if len(sp) > 1]
        if leaking:
            raise ValueError(f"Leakage component crosses splits in fold {fold_id}: {leaking[0]}")

    for pid in sorted(all_patients):
        if test_count_by_patient[pid] != 1:
            raise ValueError(f"Patient {pid} appears in test {test_count_by_patient[pid]} times (expected 1).")

    return {fold_id: assignments[fold_id] for fold_id in fold_ids}


def summarize_splits(split_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize per-fold train/val/test patient, frame, class, and batch counts."""
    summary: dict[str, Any] = {"folds": {}}
    fold_ids = sorted({int(row["outer_fold"]) for row in split_rows})
    for fold_id in fold_ids:
        fold_rows = [r for r in split_rows if int(r["outer_fold"]) == fold_id]
        fold_info: dict[str, Any] = {}
        for split in ("train", "val", "test"):
            sub = [r for r in fold_rows if r["split"] == split]
            fold_info[split] = {
                "patients": len(sub),
                "frames": sum(int(r.get("n_frames", 0)) for r in sub),
                "labels": dict(sorted(Counter(r["label"] for r in sub).items())),
                "acquisition_batches": dict(
                    sorted(Counter(r.get("acquisition_batch", "default") for r in sub).items())
                ),
            }
        summary["folds"][str(fold_id)] = fold_info
    return summary
