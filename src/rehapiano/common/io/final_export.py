"""Metadata from the curated export ``final_pre_studentov_*`` (November 2026).

The export has one folder per cohort (patients from the hospital, healthy people of the community
measurements, healthy laboratory volunteers). Every folder holds ``merania.csv`` (one row per measured
step) and a table of people (``pacienti.csv`` or ``ucastnici.csv``); the signals of a step are in
``steps/<measurement_id>_<step_id>.pkl``.

Only the metadata are taken from the export. The signals are still read from the original ``results_*``
files, which are matched by ``(measurement_id, step_id)`` exactly as before, so the preprocessing and the
quality checks do not change. The export replaces ``dataset_full.csv``, ``dataset_patients.csv`` and the
later ``dataset_*_en.csv`` corrections: it lists exactly the people and measurements that belong to the study.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Tuple, Union

import pandas as pd

from rehapiano.common.io.metadata import METADATA_COLUMNS, label_patients, read_all_metadata, read_metadata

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


def read_final_export(folders: Mapping[str, PathLike]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """``(metadata, patients)`` in the format of ``dataset_full.csv`` / ``dataset_patients.csv``.

    ``folders`` maps a cohort name to its folder; the cohort ``"patients"`` marks the patient rows.
    """

    frames = {name: read_cohort(folder) for name, folder in folders.items()}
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
