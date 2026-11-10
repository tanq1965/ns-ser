"""Đo RATE bằng Sylber (docs/decisions.md entry "2026-11-10 — Tiêu chí thử
RATE bằng Sylber (ứng viên số 1)", commit e5a1b06).

CHỈ chạy được dưới Python của D:\\DH\\envs\\sylber (cần torch, sylber). Môi
trường repo (parselmouth, không có torch) KHÔNG import được module này.

Mô hình: Segmenter(model_ckpt="sylber", speech_upstream="facebook/hubert-base-ls960",
encoding_layer=9, merge_threshold=0.8, norm_threshold=2.6) — tham số mặc định
của gói, không chỉnh (xác nhận lại ở run_gates_sylber.py, G4).

Tiền xử lý: đọc wav bằng soundfile + numpy (TƯƠNG ĐƯƠNG _read_wav_scaled,
src/perception/rate_pause_f2.py:45-52 — cùng cách nhân gain tuyến tính
10**(gain_db/20), không cắt; khác biệt DUY NHẤT: dtype float32 ở đây thay vì
float64, vì Sylber/torch cần float32). Không dùng _read_wav_scaled trực tiếp vì
file rate_pause_f2.py `import parselmouth` ở đầu — không có trong môi trường
sylber, import sẽ lỗi ngay.

Sau khi đọc: chuyển torch.Tensor shape (1, n_samples), chuẩn hoá (x-mean)/std —
ĐÚNG như nhánh wav_file của gói (sylber/model/sylber.py:83-86: 'wav, sr =
torchaudio.load(file); ...; wav = (wav - wav.mean()) / wav.std()'), rồi gọi
Segmenter qua tham số wav= (bỏ qua torchaudio.load, không cần torchcodec).

Định nghĩa (đúng entry):
- nsyll = số đoạn Sylber trả về (segments).
- span_s = đầu đoạn đầu tới cuối đoạn cuối.
- internal_sil_s = tổng khe giữa 2 đoạn liên tiếp >= 0,15 s.
- rate = nsyll / (span_s - internal_sil_s). KHÔNG dùng P-A.
- Không đoạn nào -> status 'no_speech'.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import soundfile as sf
import torch

_MIN_GAP_S = 0.15
_EXPECTED_SR = 16000

_segmenter_singleton = None


def _get_default_segmenter():
    """Tạo (1 lần, lazy) Segmenter dùng chung khi gọi measure_rate_sylber()
    không truyền segmenter= — chỉ phục vụ test đơn lẻ. Script trích đặc trưng
    hàng loạt PHẢI tự tạo và truyền segmenter= riêng để không nạp lại mô hình
    mỗi câu."""
    global _segmenter_singleton
    if _segmenter_singleton is None:
        from sylber import Segmenter

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _segmenter_singleton = Segmenter(model_ckpt="sylber", device=device)
    return _segmenter_singleton


def _read_wav_scaled_f32(wav_path: str, gain_db: float) -> np.ndarray:
    """Tương đương _read_wav_scaled (rate_pause_f2.py:45-52): đọc wav, nhân
    gain tuyến tính 10**(gain_db/20), KHÔNG cắt (clip). Khác biệt duy nhất:
    dtype float32 (không phải float64). Raise ValueError nếu không mono hoặc
    sample rate != 16000 (Sylber qua wav= không tự resample — sylber/model/
    sylber.py:88-91 — nên bắt lỗi sớm ở đây thay vì để mô hình chạy sai)."""
    samples, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        raise ValueError(f"{wav_path}: không phải mono (shape={samples.shape})")
    if sr != _EXPECTED_SR:
        raise ValueError(f"{wav_path}: sample rate {sr} != {_EXPECTED_SR}")
    gain_factor = np.float32(10.0 ** (gain_db / 20.0))
    return samples * gain_factor


def _result(nsyll: int, span_s: float, internal_sil_s: float, rate: float, status: str, segments: list) -> dict:
    return {
        "nsyll": nsyll,
        "span_s": span_s,
        "internal_sil_s": internal_sil_s,
        "rate": rate,
        "status": status,
        "segments": segments,
    }


def measure_rate_sylber(wav_path: str, gain_db: float = 0.0, segmenter=None) -> dict:
    """Đo RATE bằng Sylber từ 1 file wav. segmenter: instance Segmenter đã
    nạp sẵn (bắt buộc truyền khi xử lý nhiều câu để không nạp lại mô hình mỗi
    lần gọi); None -> dùng singleton lazy (chỉ phù hợp test đơn lẻ).

    Trả dict: nsyll, span_s, internal_sil_s, rate, status
    ('ok' | 'no_speech' | 'error:<lý do>'), segments (list [start,end] giây).
    """
    try:
        samples = _read_wav_scaled_f32(wav_path, gain_db)
    except Exception as exc:
        return _result(0, float("nan"), float("nan"), float("nan"), f"error:read_wav:{exc}", [])

    try:
        seg = segmenter if segmenter is not None else _get_default_segmenter()
        wav = torch.from_numpy(samples).unsqueeze(0)  # (1, n_samples), giong torchaudio.load
        wav = (wav - wav.mean()) / wav.std()
        output = seg(wav=wav, in_second=True)
        segments_arr = output["segments"]
        segments = segments_arr.tolist() if hasattr(segments_arr, "tolist") else list(segments_arr)
        nsyll = len(segments)

        if nsyll == 0:
            return _result(0, float("nan"), float("nan"), float("nan"), "no_speech", [])

        span_s = float(segments[-1][1] - segments[0][0])
        gaps: List[float] = [segments[i + 1][0] - segments[i][1] for i in range(nsyll - 1)]
        internal_sil_s = float(sum(g for g in gaps if g >= _MIN_GAP_S))
        artic_time = span_s - internal_sil_s

        if span_s <= 0 or artic_time <= 0:
            return _result(nsyll, span_s, internal_sil_s, float("nan"), "no_speech", segments)

        rate = nsyll / artic_time
        return _result(nsyll, span_s, internal_sil_s, rate, "ok", segments)
    except Exception as exc:
        return _result(0, float("nan"), float("nan"), float("nan"), f"error:sylber:{exc}", [])
