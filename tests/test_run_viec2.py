import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_run_viec2_fake_parts_bcd_writes_output_to_out_dir(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_viec2.py",
            "--parts",
            "B,C,D",
            "--fake",
            "--out-dir",
            str(tmp_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr

    run_dirs = list(tmp_path.glob("fake_*"))
    assert len(run_dirs) == 1
    with (run_dirs[0] / "viec2.json").open(encoding="utf-8") as f:
        payload = json.load(f)

    expected_keys = {
        "part_b_iemocap",
        "part_c_iemocap",
        "part_d_iemocap",
        "part_b_meld",
        "part_c_meld",
        "part_d_meld",
    }
    assert expected_keys <= payload.keys()

    for path in [
        REPO_ROOT / "data" / "iemocap" / "features_train_FAKE.csv",
        REPO_ROOT / "data" / "meld" / "features_train_FAKE.csv",
    ]:
        df = pd.read_csv(path)
        assert set(df["split"].unique()) == {"train"}
