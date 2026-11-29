"""Unit tests for the curated export reader (final_pre_studentov_*). Run from the project root:

    python -m unittest discover tests
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rehapiano.common.io.final_export import (  # noqa: E402
    final_export_available,
    load_study_metadata,
    read_final_export,
)
from rehapiano.common.io.metadata import METADATA_COLUMNS  # noqa: E402

MEASUREMENT_P = "11111111-1111-1111-1111-111111111111"
MEASUREMENT_H = "22222222-2222-2222-2222-222222222222"
EF_PATIENT = "d2e6b7bd-a952-4652-afe3-9888e29ac205"
EF_HEALTHY = "5867ebbc-a463-4d20-8b20-50df7c64ace7"
RHYTHM_HEALTHY = "1e177cdd-0baf-42fe-b297-fbeba73ea828"

HEADER = "patient_id;measurement_id;measurement_number;timestamp;step_number;step_type;additional_data;filename\n"


def write_folder(folder: Path, people_file: str, people: str, steps: str) -> None:
    folder.mkdir()
    (folder / people_file).write_text("﻿patient_id;age;gender;height;weight;hand;extra\n" + people,
                                      encoding="utf-8")
    (folder / "merania.csv").write_text(HEADER + steps, encoding="utf-8")


class FinalExportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        write_folder(root / "nemocnica", "pacienti.csv", "AAAA-BBBB;70;male;170;80;;x\n",
                     f"AAAA-BBBB;{MEASUREMENT_P};1;2025-08-12 09:56:01;1;EXACT_FORCE;{{}};"
                     f"{MEASUREMENT_P}_{EF_PATIENT}.pkl\n")
        write_folder(root / "zdravi", "ucastnici.csv", "091101;67;female;162;69;right;nie\n",
                     f"091101;{MEASUREMENT_H};1;2026-11-09 09:04:21;1;EXACT_FORCE;{{}};{MEASUREMENT_H}_{EF_HEALTHY}.pkl\n"
                     f"091101;{MEASUREMENT_H};1;2026-11-09 09:04:21;3;RHYTHM;[];{MEASUREMENT_H}_{RHYTHM_HEALTHY}.pkl\n")
        self.folders = {"patients": root / "nemocnica", "community": root / "zdravi"}

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_rows_and_step_ids(self) -> None:
        metadata, patients = read_final_export(self.folders)
        self.assertEqual(list(metadata.columns), METADATA_COLUMNS)
        self.assertEqual(len(metadata), 3)
        self.assertEqual(set(metadata["step_id"]), {EF_PATIENT, EF_HEALTHY, RHYTHM_HEALTHY})
        self.assertEqual(metadata.loc[metadata["patient_id"] == "091101", "age"].iloc[0], "67")
        self.assertEqual(list(patients["patient_id"]), ["AAAA-BBBB"])

    def test_patients_are_labelled(self) -> None:
        labelled, source = load_study_metadata(self.folders, "missing.csv", [], "missing.csv")
        self.assertEqual(source, "final_pre_studentov")
        flags = labelled.set_index("patient_id")["is_patient"].groupby(level=0).max()
        self.assertEqual(flags["AAAA-BBBB"], 1)
        self.assertEqual(flags["091101"], 0)

    def test_missing_export_is_detected(self) -> None:
        self.assertTrue(final_export_available(self.folders))
        self.assertFalse(final_export_available({"patients": Path(self.tmp.name) / "none"}))

    def test_person_in_two_cohorts_is_rejected(self) -> None:
        folder = Path(self.tmp.name) / "zdravi2"
        write_folder(folder, "ucastnici.csv", "AAAA-BBBB;70;male;170;80;right;nie\n",
                     f"AAAA-BBBB;{MEASUREMENT_H};1;2026-11-09 09:04:21;1;EXACT_FORCE;{{}};"
                     f"{MEASUREMENT_H}_{EF_HEALTHY}.pkl\n")
        with self.assertRaises(ValueError):
            read_final_export({**self.folders, "laboratory": folder})


if __name__ == "__main__":
    unittest.main()
