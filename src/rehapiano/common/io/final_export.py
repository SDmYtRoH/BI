"""Metadata from the curated export ``final_pre_studentov_*``.

The export has one folder per cohort (patients from the hospital, healthy people of the community
measurements, healthy laboratory volunteers). Every folder holds ``merania.csv`` (one row per measured
step) and a table of people (``pacienti.csv`` or ``ucastnici.csv``); the signals of a step are in
``steps/<measurement_id>_<step_id>.pkl``.

The export replaces ``dataset_full.csv``, ``dataset_patients.csv`` and the later ``dataset_*_en.csv``
corrections: it lists exactly the people and measurements that belong to the study. The signals are read
from its ``steps/*.pkl`` files. They hold the same samples as the original ``results_*`` files (checked on
the data: identical timestamps and values), but the export has a file for every step, while some
steps have no ``results_*`` file. Preprocessing and quality checks do not change.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Tuple, Union

import pandas as pd

from rehapiano.common.config import MATCH_KEY, PATIENT_INCLUSION_COLUMN, PATIENT_INCLUSION_PATTERN
from rehapiano.common.io.metadata import (
    METADATA_COLUMNS,
    UNMATCHED_COLUMNS,
    filter_target_steps,
    label_patients,
    read_all_metadata,
    read_metadata,
    to_project_relative,
)

PathLike = Union[str, Path]

PEOPLE_FILES = ("pacienti.csv", "ucastnici.csv")
PEOPLE_COLUMNS = ["patient_id", "age", "height", "weight", "gender", "hand"]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, na_values=[""], encoding="utf-8-sig")


def read_people(folder: PathLike) -> pd.DataFrame:
    """All columns of the people table of one export folder (demographics, questionnaire, clinical form)."""

    folder = Path(folder)
    for name in PEOPLE_FILES:
        if (folder / name).is_file():
            return _read_csv(folder / name)
    raise FileNotFoundError(f"{folder}: none of {PEOPLE_FILES}")


def read_cohort(folder: PathLike) -> pd.DataFrame:
    """Metadata rows (``METADATA_COLUMNS``) of one export folder: ``merania.csv`` joined with its people."""

    folder = Path(folder)
    steps = _read_csv(folder / "merania.csv")
    people = read_people(folder)[PEOPLE_COLUMNS]
    missing = set(steps["patient_id"]) - set(people["patient_id"])
    if missing:
        raise ValueError(f"{folder}: {len(missing)} people of merania.csv are missing in the people table")
    # filename = "<measurement_id>_<step_id>.pkl"
    step_id = steps["filename"].str.replace(r"\.pkl$", "", regex=True).str.split("_").str[-1]
    if not (steps["filename"].str.split("_").str[0] == steps["measurement_id"]).all():
        raise ValueError(f"{folder}: filename does not start with measurement_id")
    rows = steps.assign(step_id=step_id).merge(people, on="patient_id", how="left", validate="many_to_one")
    return rows[METADATA_COLUMNS].copy()


def included_patients(people: pd.DataFrame, column: str = PATIENT_INCLUSION_COLUMN,
                      pattern: str = PATIENT_INCLUSION_PATTERN) -> set:
    """IDs of patients that enter the analysis: the answer in ``column`` (q9, degree of paresis) matches
    ``pattern`` (a paresis of the hand). A patient without the column is kept."""

    if column not in people.columns:
        return set(people["patient_id"])
    answer = people[column].fillna("")
    return set(people.loc[answer.str.contains(pattern, regex=True), "patient_id"])


def read_final_export(folders: Mapping[str, PathLike]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(metadata, patients)`` in the format of ``dataset_full.csv`` / ``dataset_patients.csv``.

    ``folders`` maps a cohort name to its folder; the cohort ``"patients"`` marks the patient rows.
    Only patients selected by :func:`included_patients` are kept.
    """

    frames = {name: read_cohort(folder) for name, folder in folders.items()}
    if "patients" in frames:
        keep = included_patients(read_people(folders["patients"]))
        frames["patients"] = frames["patients"][frames["patients"]["patient_id"].isin(keep)].reset_index(drop=True)
    metadata = pd.concat(frames.values(), ignore_index=True)
    shared = set(frames.get("patients", pd.DataFrame(columns=["patient_id"]))["patient_id"]) & set(
        pd.concat([frame for name, frame in frames.items() if name != "patients"] or [pd.DataFrame(
            columns=["patient_id"])])["patient_id"])
    if shared:
        raise ValueError(f"{len(shared)} IDs are both a patient and a healthy person: {sorted(shared)[:5]}")
    patients = frames["patients"] if "patients" in frames else metadata.iloc[0:0]
    return metadata, patients


def final_export_available(folders: Mapping[str, PathLike]) -> bool:
    return all((Path(folder) / "merania.csv").is_file() for folder in folders.values())


def load_study_metadata(final_dirs: Mapping[str, PathLike], full_csv: PathLike, update_csvs, patients_csv: PathLike,
                        legacy: bool = False) -> Tuple[pd.DataFrame, str]:
    """Labelled metadata (``label_patients``) and the name of its source.

    The curated export is used when it is present; ``legacy=True`` or a missing export falls back to
    ``dataset_full.csv`` + updates + ``dataset_patients.csv``.
    """

    if not legacy and final_export_available(final_dirs):
        metadata, patients = read_final_export(final_dirs)
        return label_patients(metadata, patients), "final_pre_studentov"
    return label_patients(read_all_metadata(full_csv, update_csvs), read_metadata(patients_csv)), "dataset_full.csv"


def build_export_manifest(metadata: pd.DataFrame, folders: Mapping[str, PathLike], step_ids, step_type: str
                          ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Manifest in the format of ``metadata.build_manifest``, with the export ``.pkl`` files as recordings.

    ``metadata`` is the output of :func:`load_study_metadata`. A metadata row of ``step_type`` / ``step_ids``
    whose file is missing is reported in ``unmatched`` with the reason ``missing_file``.
    """

    files = {}
    for folder in folders.values():
        for path in (Path(folder) / "steps").glob("*.pkl"):
            files[path.stem] = path
    target = filter_target_steps(metadata, step_ids, step_type)
    rows, unmatched = [], []
    for record in target.to_dict("records"):
        path = files.get(f"{record['measurement_id']}_{record['step_id']}")
        if path is None:
            unmatched.append({"file_path": "", "file_uuid": record["measurement_id"],
                              "payload_step_id": record["step_id"], "reason": "missing_file",
                              "detail": "no steps/*.pkl for this metadata row"})
            continue
        if record["n_metadata_rows"] > 1:
            unmatched.append({"file_path": to_project_relative(path), "file_uuid": record["measurement_id"],
                              "payload_step_id": record["step_id"], "reason": "multiple_matches", "detail": ""})
            continue
        rows.append({"file_path": to_project_relative(path), "file_uuid": record["measurement_id"], **record})
    manifest = pd.DataFrame(rows).drop_duplicates(MATCH_KEY).rename(columns={"hand": "metadata_hand"})
    if not manifest.empty:
        manifest = manifest.drop(columns="n_metadata_rows").sort_values(["patient_id", "timestamp", "file_path"])
        leading = ["file_path", "file_uuid", "patient_id", "measurement_id", "step_id", "step_type", "is_patient"]
        manifest = manifest[leading + [c for c in manifest.columns if c not in leading]]
    return manifest.reset_index(drop=True), pd.DataFrame(unmatched, columns=UNMATCHED_COLUMNS)


def build_study_manifest(metadata: pd.DataFrame, source: str, final_dirs: Mapping[str, PathLike],
                         measurements_dir: PathLike, step_ids, step_type: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Export ``.pkl`` files for metadata from the export, ``results_*`` files otherwise."""

    from rehapiano.common.io.metadata import build_manifest

    if source == "final_pre_studentov":
        return build_export_manifest(metadata, final_dirs, step_ids, step_type)
    return build_manifest(metadata, measurements_dir, step_ids, step_type)
