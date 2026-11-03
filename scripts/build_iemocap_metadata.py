"""Script: lấy nhãn IEMOCAP + chia split + kiểm tra forced-alignment
(docs/specs/spec_iemocap_prep.md mục 2-4). Chỉ đọc dữ liệu IEMOCAP.
"""

from __future__ import annotations

import collections
import math
import os
import random
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.iemocap import assign_splits, build_metadata, read_phseg  # noqa: E402

EXPECTED_N_4CLASS = 5531
EXPECTED_N_SPEAKERS = 10
FRAME_UNIT_SAMPLE_SIZE = 50
FRAME_UNIT_SEED = 2026


def fail(title: str, detail: str) -> None:
    print(f"\n[DỪNG] {title}")
    print(detail)
    sys.exit(1)


def main() -> None:
    env_path = REPO_ROOT / ".env"
    load_dotenv(env_path)
    root_value = os.environ.get("IEMOCAP_ROOT")
    if not root_value:
        fail(
            "Thiếu IEMOCAP_ROOT",
            "Biến môi trường IEMOCAP_ROOT chưa có trong .env hoặc process env. "
            "Không tự đoán đường dẫn — hãy đặt IEMOCAP_ROOT trong .env rồi chạy lại.",
        )

    root_path = Path(root_value)
    if not root_path.is_absolute():
        # Resolve theo vị trí file .env (= repo root), không theo cwd lúc chạy script.
        root_path = env_path.parent / root_path
    root_path = root_path.resolve()

    if not root_path.exists():
        fail("IEMOCAP_ROOT không tồn tại", f"Đường dẫn resolve ra: {root_path}")

    print(f"IEMOCAP_ROOT (resolved theo repo root): {root_path}")

    print("\n=== Bước 3: build_metadata() ===")
    df = build_metadata(root_path)
    print(f"Tổng số dòng nhãn (mọi emotion_raw): {len(df)}")

    # --- Kiểm tra bắt buộc mục 2 ---

    # 1) Số dòng nhãn vs số file wav thật có trên đĩa.
    wav_files_on_disk = {
        p.relative_to(root_path).as_posix() for p in root_path.glob("Session*/sentences/wav/*/*.wav")
    }
    labeled_wav_relpaths = set(df["wav_relpath"])
    labels_without_wav = sorted(labeled_wav_relpaths - wav_files_on_disk)
    wav_without_label = sorted(wav_files_on_disk - labeled_wav_relpaths)
    print(f"\n[Kiểm tra 1] Số dòng nhãn: {len(df)}; số file wav trên đĩa: {len(wav_files_on_disk)}")
    print(f"  Câu có nhãn nhưng KHÔNG có wav: {len(labels_without_wav)} {labels_without_wav[:10]}")
    print(f"  Wav không có nhãn tương ứng: {len(wav_without_label)} {wav_without_label[:10]}")

    # 2) Số câu 4 lớp = 5.531.
    n_4class = int(df["emotion_4class"].notna().sum())
    print(f"\n[Kiểm tra 2] Số câu emotion_4class khác trống: {n_4class} (kỳ vọng {EXPECTED_N_4CLASS})")
    if n_4class != EXPECTED_N_4CLASS:
        dist = df["emotion_raw"].value_counts()
        fail(
            f"Số câu 4 lớp = {n_4class}, khác {EXPECTED_N_4CLASS}",
            f"Phân bố emotion_raw:\n{dist}",
        )

    # 3) Đúng 10 speaker, mỗi speaker 1 session.
    speaker_sessions = df.groupby("speaker_id")["session"].nunique()
    n_speakers = df["speaker_id"].nunique()
    multi_session_speakers = speaker_sessions[speaker_sessions > 1]
    print(f"\n[Kiểm tra 3] Số speaker_id: {n_speakers} (kỳ vọng {EXPECTED_N_SPEAKERS})")
    if n_speakers != EXPECTED_N_SPEAKERS or len(multi_session_speakers) > 0:
        fail(
            "Vi phạm ràng buộc speaker/session",
            f"n_speakers={n_speakers}, speaker xuất hiện >1 session:\n{multi_session_speakers}",
        )

    # 4) act trong [1, 5].
    act_out_of_range = df[(df["act"] < 1) | (df["act"] > 5)]
    print(f"\n[Kiểm tra 4] Số dòng act ngoài [1,5]: {len(act_out_of_range)}")
    if len(act_out_of_range) > 0:
        fail("Có act ngoài [1,5]", str(act_out_of_range[["audio_id", "act"]]))

    # 5) Toàn bộ wav dùng tới (có duration_wav, tức file tồn tại) phải 16kHz mono.
    import soundfile as sf

    bad_wavs = []
    for row in df.dropna(subset=["duration_wav"]).itertuples():
        info = sf.info(root_path / row.wav_relpath)
        if info.samplerate != 16000 or info.channels != 1:
            bad_wavs.append((row.wav_relpath, info.samplerate, info.channels))
    print(f"\n[Kiểm tra 5] Số wav không phải 16kHz mono: {len(bad_wavs)}")
    if bad_wavs:
        fail("Có wav không phải 16kHz mono", str(bad_wavs[:20]))

    # 6) |duration_wav - duration_label|.
    diff = (df["duration_wav"] - df["duration_label"]).abs()
    print(f"\n[Kiểm tra 6] Phân bố |duration_wav - duration_label| (giây):")
    print(diff.describe())
    over_threshold = df[diff > 0.1][["audio_id", "duration_wav", "duration_label"]]
    print(f"  Số câu lệch > 0,1s: {len(over_threshold)}")
    if len(over_threshold) > 0:
        print(over_threshold.to_string())

    print("\n=== Bước 4: assign_splits() ===")
    df = assign_splits(df, val_fraction=0.15, seed=2026)

    leak = df.groupby("dialog_id")["split"].nunique()
    leaking_dialogs = leak[leak > 1]
    if len(leaking_dialogs) > 0:
        fail("Có dialog_id nằm ở nhiều split", str(leaking_dialogs))

    session5_not_test = df[(df["session"] == 5) & (df["split"] != "test")]
    if len(session5_not_test) > 0:
        fail("Có câu Session 5 nằm ngoài test", str(session5_not_test[["audio_id", "split"]]))

    print("Danh sách dialog_id thuộc val theo session:")
    for session in range(1, 5):
        val_dialogs = sorted(df.loc[(df["session"] == session) & (df["split"] == "val"), "dialog_id"].unique())
        print(f"  Session {session}: {val_dialogs}")

    print("\nSố câu theo split:")
    print(df["split"].value_counts())

    print("\n=== Bước 5 (chỉ kiểm tra): forced alignment ===")
    n_has_alignment_4class = int(df.loc[df["emotion_4class"].notna(), "has_alignment"].sum())
    print(f"Số câu 4 lớp có has_alignment=True: {n_has_alignment_4class}")

    train_with_alignment = df[(df["split"] == "train") & (df["has_alignment"])]
    random.seed(FRAME_UNIT_SEED)
    sample_rows = train_with_alignment.sample(
        n=min(FRAME_UNIT_SAMPLE_SIZE, len(train_with_alignment)), random_state=FRAME_UNIT_SEED
    )

    ratios = []
    for row in sample_rows.itertuples():
        phseg_path = (
            root_path
            / f"Session{row.session}"
            / "sentences"
            / "ForcedAlignment"
            / row.dialog_id
            / f"{row.audio_id}.phseg"
        )
        last_efrm = None
        with phseg_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                tokens = line.split()
                if not tokens:
                    continue
                try:
                    int(tokens[0])
                except ValueError:
                    continue
                last_efrm = int(tokens[1])
        ratios.append(last_efrm / row.duration_wav)

    ratios_series = pd.Series(ratios)
    print(f"\nTỉ số EFrm_cuối / duration_wav trên {len(ratios)} câu train ngẫu nhiên (seed {FRAME_UNIT_SEED}):")
    print(ratios_series.describe())
    print(
        "  -> Ổn định quanh ~100 (10ms/khung) là kỳ vọng chuẩn HTK forced alignment; "
        "GIỮ NGUYÊN KẾT QUẢ THẬT ở trên, không tự làm tròn cho khớp."
    )

    print("\nPhân bố nhãn trong .wdseg / .phseg (để xác định nhãn im lặng):")
    for ext, label_index in [("wdseg", 3), ("phseg", 3)]:
        counter: collections.Counter = collections.Counter()
        files = list(root_path.glob(f"Session*/sentences/ForcedAlignment/*/*.{ext}"))
        for fp in files[:2000]:
            with fp.open(encoding="utf-8", errors="replace") as f:
                for line in f:
                    tokens = line.split()
                    if not tokens:
                        continue
                    try:
                        int(tokens[0])
                    except ValueError:
                        continue
                    if len(tokens) > label_index:
                        counter[tokens[label_index]] += 1
        print(f"  .{ext} (mẫu {min(len(files), 2000)}/{len(files)} file), top 5: {counter.most_common(5)}")

    missing_alignment_4class = df[df["emotion_4class"].notna() & ~df["has_alignment"]][
        ["audio_id", "dialog_id", "session", "split"]
    ]
    print(f"\nCâu 4 lớp thiếu alignment (has_alignment=False, KHÔNG bị loại khỏi metadata):")
    print(missing_alignment_4class.to_string(index=False))

    print("\n=== Báo cáo cho DATA_CARD ===")

    df_4class = df[df["emotion_4class"].notna()]

    print("\nSố câu theo emotion_4class x session (toàn bộ metadata):")
    print(df.pivot_table(index="emotion_4class", columns="session", values="audio_id", aggfunc="count", fill_value=0))

    print("\nSố câu 4 lớp theo speaker_id:")
    print(df_4class.groupby("speaker_id")["audio_id"].count())

    print("\nTỉ lệ câu có act = 3,0 trên tập con 4 lớp, theo split:")
    pct_act_3_by_split = df_4class.groupby("split")["act"].apply(lambda s: (s == 3.0).mean() * 100)
    print(pct_act_3_by_split)
    print(f"  Toàn bộ 4 lớp: {(df_4class['act'] == 3.0).mean() * 100:.2f}%")

    print("\nSố dialog và số câu 4 lớp theo session x split:")
    dialog_counts = df_4class.groupby(["session", "split"])["dialog_id"].nunique().unstack(fill_value=0)
    sentence_counts = df_4class.groupby(["session", "split"])["audio_id"].count().unstack(fill_value=0)
    print("Số dialog (4 lớp):")
    print(dialog_counts)
    print("Số câu (4 lớp):")
    print(sentence_counts)

    print("\n=== Ghi data/iemocap/metadata.csv ===")
    out_dir = REPO_ROOT / "data" / "iemocap"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metadata.csv"
    df.to_csv(out_path, index=False)
    print(f"Đã ghi {out_path} ({len(df)} dòng). File này nằm trong .gitignore (data/iemocap/).")


if __name__ == "__main__":
    main()
