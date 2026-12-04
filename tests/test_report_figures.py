"""Tests for the IEEE handoff and fail-closed provenance boundary."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from scripts import freeze_report_figures as figures
from scripts import report_figure_contract as contract


class ReportFigureTests(unittest.TestCase):
    def test_archive_build_and_sha256_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "figures"
            result = figures.build(out)
            self.assertEqual(result["mode"], "archive_only_figure5_provisional")
            self.assertFalse(result["official_training_hash_verified"])
            self.assertTrue((out / "fig5_coefficients_provisional.pdf").is_file())
            self.assertFalse((out / "fig5_coefficients.pdf").exists())
            self.assertEqual(len(result["file_sha256"]), 6)
            for name, digest in result["file_sha256"].items():
                self.assertEqual(contract.file_sha256(out / name), digest)
            for name in figures.ARCHIVE_PNGS:
                self.assertEqual((out / name).read_bytes(), (figures.PHASE4/name).read_bytes())
            with self.assertRaises(FileExistsError):
                figures.build(out)

    def test_bad_training_checksum_rejected_before_rendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            fake = base / "wrong_train.csv"
            fake.write_text("target_points\n18\n")
            out = base / "report"
            with self.assertRaisesRegex(ValueError, "Official CSV checksum mismatch"):
                figures.build(out, train=fake, validation=fake, test_dir=base)
            self.assertFalse(out.exists())

    def test_incomplete_verified_input_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "requires all three"):
                figures.build(Path(tmp)/"out", train=Path(tmp)/"train.csv")

    def test_missing_official_input_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"missing.csv"
            with self.assertRaisesRegex(FileNotFoundError, "Official Blueprint CSV missing"):
                contract.verify_official_csvs(p, p)

    def test_validation_table_mismatch(self):
        rq1 = pd.read_csv(figures.EVIDENCE/"rq1_metrics.csv")
        rq2 = pd.read_csv(figures.EVIDENCE/"rq2_metrics.csv")
        figures.check_validation_tables(rq1, rq2)
        rq1.loc[0, "MAE"] += 0.01
        with self.assertRaisesRegex(ValueError, "official tables"):
            figures.check_validation_tables(rq1, rq2)

    def test_histogram_rejects_truncated_tail_and_extra_row(self):
        summary, baseline, hist = figures.archived_aggregates()
        with self.assertRaisesRegex(ValueError, "excludes rows"):
            figures.check_aggregates(summary, baseline, hist[hist.start_pts < 60])
        corrupt = hist.copy()
        corrupt.loc[0, "count"] += 1
        with self.assertRaisesRegex(ValueError, "excludes rows"):
            figures.check_aggregates(summary, baseline, corrupt)

    def test_holdout_manifest_rejects_local_cache(self):
        manifest = {
            "candidate":"M1_F1","alpha":100.0,"solver":"svd",
            "train_sha256":contract.TRAIN_SHA,"validation_sha256":contract.VALIDATION_SHA,
            "protocol_sha256":contract.protocol_sha256(),"cutoff":contract.CUTOFF,
            "training_rows":83461,"validation_rows":21204,"source_games":248,
            "eligible_games":104,"eligible_players":307,"first_eligible_date":"2026-11-07",
            "last_eligible_date":"2026-11-22",
            "coverage":{"source_rows":5545,"clean_rows":1496,"excluded_rows":4049},
        }
        contract.verify_holdout_manifest(manifest)
        manifest["training_rows"] = 83462
        with self.assertRaisesRegex(ValueError,"training_rows"):
            contract.verify_holdout_manifest(manifest)

    def test_archive_png_integrity_rejects_modified_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in figures.ARCHIVE_PNGS:
                (tmp/name).write_bytes(b"not the archived graphic")
            with patch.object(figures, "PHASE4", tmp):
                with self.assertRaisesRegex(ValueError,"Archived holdout image changed"):
                    figures.copy_archived_holdout(tmp)


if __name__ == "__main__":
    unittest.main()
