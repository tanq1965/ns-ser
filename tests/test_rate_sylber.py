"""Test rate_sylber — CHỈ chạy thật được dưới Python của D:\\DH\\envs\\sylber
(cần torch, sylber). Dưới pytest của môi trường repo (không có torch), 2 test
này tự SKIP qua importorskip — không fail, không lỗi collect, giữ sạch
baseline `pytest -q` của repo.

Chạy thật (không qua pytest — pytest không có trong env sylber, không được
cài thêm theo ràng buộc của việc "RATE bằng Sylber"):
    D:\\DH\\envs\\sylber\\Scripts\\python.exe tests\\test_rate_sylber.py
"""

import sys
import tempfile
from pathlib import Path

try:
    import pytest
except ImportError:  # moi truong D:\DH\envs\sylber khong co pytest (khong duoc cai them)
    pytest = None

if pytest is not None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("sylber")
else:
    import torch  # noqa: F401
    import sylber  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from perception.rate_sylber import measure_rate_sylber  # noqa: E402


def _silence_wav(path: Path, dur_s: float = 1.0, sr: int = 16000) -> None:
    sf.write(str(path), np.zeros(int(dur_s * sr), dtype="float32"), sr, subtype="FLOAT")


def _make_segmenter():
    from sylber import Segmenter

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return Segmenter(model_ckpt="sylber", device=device)


def test_total_silence_gives_no_speech_status_without_raising():
    segmenter = _make_segmenter()
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "silence.wav"
        _silence_wav(wav_path)
        result = measure_rate_sylber(str(wav_path), segmenter=segmenter)

    assert result["status"] == "no_speech", f"status={result['status']}"
    assert result["nsyll"] == 0


def test_gain_pm3db_gives_identical_segments():
    import librosa

    segmenter = _make_segmenter()

    src_path = librosa.ex("libri1")
    y, sr = librosa.load(src_path, sr=16000, mono=True)

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "libri1_16k_mono.wav"
        sf.write(str(wav_path), y.astype("float32"), 16000, subtype="FLOAT")

        base = measure_rate_sylber(str(wav_path), gain_db=0.0, segmenter=segmenter)
        up = measure_rate_sylber(str(wav_path), gain_db=3.0, segmenter=segmenter)
        down = measure_rate_sylber(str(wav_path), gain_db=-3.0, segmenter=segmenter)

    assert base["status"] == "ok", base["status"]
    for other, label in ((up, "+3dB"), (down, "-3dB")):
        assert other["status"] == "ok", f"{label}: status={other['status']}"
        assert other["nsyll"] == base["nsyll"], f"{label}: nsyll {other['nsyll']} != {base['nsyll']}"
        assert other["segments"] == base["segments"], f"{label}: segments khac base"


if __name__ == "__main__":
    tests = [
        test_total_silence_gives_no_speech_status_without_raising,
        test_gain_pm3db_gives_identical_segments,
    ]
    n_fail = 0
    for fn in tests:
        print(f"=== {fn.__name__} ===")
        try:
            fn()
            print("PASS")
        except AssertionError as exc:
            print(f"FAIL: {exc}")
            n_fail += 1
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: {exc!r}")
            n_fail += 1
        print()
    print(f"{len(tests) - n_fail}/{len(tests)} passed")
    sys.exit(1 if n_fail else 0)
