"""Fail-closed provenance checks for report figures; never accept row count alone."""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.experiment_config import SPLITS, protocol_sha256
from scripts.modeling import file_sha256, load_clean_split, validate_split_order

# Appendix C.4 of the executed Blueprint notebook, also used by evaluate_rq3.py.
TRAIN_SHA = "8dd8238d58def16ef522e55c0b648f4bbc1619830e0dda7c10329639499b6cdb"
VALIDATION_SHA = "667d89f375d6d7c23f8f3deb0acbaa2c6711aec51273199e38c132eed54e99b5"
CUTOFF = "2026-11-22"
COUNTS = {"Train": 83461, "Validation": 21204, "Holdout": 1496}


def verify_official_csvs(train_path, validation_path):
    """Validate byte identities, complete-case contracts and chronological splits."""
    for path, expected in [(train_path, TRAIN_SHA), (validation_path, VALIDATION_SHA)]:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Official Blueprint CSV missing: {path}. "
                                    "Obtain the checksum-matched team local-test/RQ3 package.")
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(f"Official CSV checksum mismatch for {path}: "
                             f"expected {expected}, got {actual}. Do not use a refreshed cache.")
    train = load_clean_split(train_path, SPLITS["train"])
    val = load_clean_split(validation_path, SPLITS["validation"])
    if (len(train), len(val)) != (COUNTS["Train"], COUNTS["Validation"]):
        raise ValueError("Official train/validation counts disagree")
    validate_split_order(train, val)
    return train, val


def verify_holdout_manifest(manifest):
    """Check that RQ3 artifacts describe the frozen candidate and exact cohort."""
    expected = {
        "candidate": "M1_F1", "alpha": 100.0, "solver": "svd",
        "train_sha256": TRAIN_SHA, "validation_sha256": VALIDATION_SHA,
        "protocol_sha256": protocol_sha256(), "cutoff": CUTOFF,
        "training_rows": COUNTS["Train"], "validation_rows": COUNTS["Validation"],
        "source_games": 248, "eligible_games": 104, "eligible_players": 307,
        "first_eligible_date": "2026-11-07", "last_eligible_date": CUTOFF,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"RQ3 manifest mismatch: {field}")
    coverage = manifest.get("coverage", {})
    for field, value in {"source_rows":5545, "clean_rows":1496,
                         "excluded_rows":4049}.items():
        if coverage.get(field) != value:
            raise ValueError(f"RQ3 coverage mismatch: {field}")


def verify_holdout_predictions(preds):
    """Validate archived cohort keys, error signs and published rounded metrics."""
    if (len(preds) != COUNTS["Holdout"] or
            preds.duplicated(["game_id", "player_id"]).any() or
            preds["player_id"].nunique() != 307 or preds["game_id"].nunique() != 104):
        raise ValueError("RQ3 prediction cohort mismatch")
    dates = pd.to_datetime(preds["game_date"], errors="raise")
    if (str(dates.min().date()), str(dates.max().date())) != ("2026-11-07", CUTOFF):
        raise ValueError("RQ3 prediction dates mismatch")
    cols = ["target_points", "ridge_points", "baseline_points",
            "ridge_points_error", "baseline_points_error"]
    values = preds[cols].to_numpy(float)
    if not np.isfinite(values).all() or (preds["target_points"] < 0).any():
        raise ValueError("Nonfinite or invalid RQ3 outcome/prediction")
    for name, expected in [
        ("ridge_points", (4.875, 6.404)), ("baseline_points", (4.922, 6.493)),
    ]:
        err = preds[name] - preds["target_points"]
        np.testing.assert_allclose(err, preds[name + "_error"], rtol=0, atol=1e-10)
        np.testing.assert_allclose([np.abs(err).mean(), np.sqrt(np.square(err).mean())],
                                   expected, rtol=0, atol=0.00050001)
