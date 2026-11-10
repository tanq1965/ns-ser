"""Trích RATE bằng Sylber (docs/decisions.md entry "2026-11-10 — Tiêu chí thử
RATE bằng Sylber", commit e5a1b06).

Chạy bằng Python D:\\DH\\envs\\sylber (cần torch, sylber; KHÔNG có dotenv —
đọc đường dẫn tuyệt đối đã ghi sẵn bởi scripts/select_sentences_for_sylber.py,
không tự resolve IEMOCAP_ROOT).

--split train|val. train: tính gain 0, +3, -3 trong CÙNG một lần nạp mô hình
mỗi tiến trình (gộp G3 vào đây, không làm script run_g3_sylber.py riêng theo
yêu cầu). val: chỉ gain 0.
2 tiến trình song song (multiprocessing.Pool), mỗi tiến trình tự nạp 1
Segmenter dùng cho mọi câu được giao (không nạp lại mỗi câu).

--limit N: chỉ xử lý N câu đầu (đo tốc độ/ETA trước khi chạy hết).

Ghi:
- rate_sylber_{split}.csv (gain 0)
- (chỉ train) rate_sylber_train_gain_p3.csv, rate_sylber_train_gain_m3.csv
Cột: audio_id, nsyll, span_s, internal_sil_s, rate, status.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

N_PROCESSES = 2
GAINS_TRAIN = (0.0, 3.0, -3.0)
GAINS_VAL = (0.0,)
RESULT_COLUMNS = ["audio_id", "nsyll", "span_s", "internal_sil_s", "rate", "status"]

_worker_segmenter = None
_worker_gains: tuple = ()


def _init_worker(gains: tuple) -> None:
    global _worker_segmenter, _worker_gains
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import torch
    from sylber import Segmenter

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _worker_segmenter = Segmenter(model_ckpt="sylber", device=device)
    _worker_gains = gains


def _process_one(args: tuple) -> dict:
    audio_id, wav_abs_path = args
    from perception.rate_sylber import measure_rate_sylber

    try:
        import psutil

        rss_mib = psutil.Process().memory_info().rss / (1024**2)
    except ImportError:
        rss_mib = 0.0

    per_gain = {}
    for gain_db in _worker_gains:
        result = measure_rate_sylber(wav_abs_path, gain_db=gain_db, segmenter=_worker_segmenter)
        result.pop("segments", None)
        per_gain[gain_db] = result

    return {"audio_id": audio_id, "per_gain": per_gain, "rss_mib": rss_mib}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=["train", "val"])
    parser.add_argument("--limit", type=int, default=None, help="Chỉ xử lý N câu đầu (đo toc do/ETA)")
    args = parser.parse_args()

    list_path = REPO_ROOT / "scratch" / f"sylber_sentence_list_{args.split}.csv"
    sentences = pd.read_csv(list_path)
    if args.limit is not None:
        sentences = sentences.head(args.limit)
    print(f"Số câu xử lý ({args.split}): {len(sentences)} (limit={args.limit})")

    gains = GAINS_TRAIN if args.split == "train" else GAINS_VAL
    tasks = list(zip(sentences["audio_id"], sentences["wav_abs_path"]))

    t0 = time.perf_counter()
    with mp.Pool(processes=N_PROCESSES, initializer=_init_worker, initargs=(gains,)) as pool:
        records = pool.map(_process_one, tasks)
    elapsed = time.perf_counter() - t0

    n = len(records)
    per_sentence = elapsed / n if n else float("nan")
    print(f"Số tiến trình song song: {N_PROCESSES}")
    print(f"Thời gian: {elapsed:.1f}s cho {n} câu ({per_sentence:.3f}s/câu)")
    max_rss = max((r["rss_mib"] for r in records), default=0.0)
    print(f"RAM tối đa (RSS lấy mẫu sau mỗi câu, 1 trong {N_PROCESSES} tiến trình): {max_rss:.1f} MiB")

    for gain_db in gains:
        rows = []
        for rec in records:
            row = dict(rec["per_gain"][gain_db])
            row["audio_id"] = rec["audio_id"]
            rows.append(row)
        df = pd.DataFrame.from_records(rows, columns=RESULT_COLUMNS)

        if gain_db == 0.0:
            suffix = ""
        elif gain_db == 3.0:
            suffix = "_gain_p3"
        elif gain_db == -3.0:
            suffix = "_gain_m3"
        else:
            suffix = f"_gain_{gain_db}"

        out_path = REPO_ROOT / "data" / "iemocap" / f"rate_sylber_{args.split}{suffix}.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        status_counts = df["status"].value_counts(dropna=False).to_dict()
        print(f"Đã ghi {out_path} ({len(df)} dòng). status: {status_counts}")


if __name__ == "__main__":
    main()
