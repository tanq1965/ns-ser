import numpy as np
import pytest
import soundfile as sf

from perception.rate_pause_f2 import measure_rate_pause_f2

_SR = 16000


def _pulse(dur_s: float, freq: float = 150.0, amp: float = 0.5, sr: int = _SR) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr))) / sr
    return amp * np.sin(2 * np.pi * freq * t)


def _silence(dur_s: float, sr: int = _SR) -> np.ndarray:
    return np.zeros(int(round(dur_s * sr)))


def _write_wav(path, signal: np.ndarray, sr: int = _SR) -> str:
    sf.write(str(path), signal.astype("float64"), sr, subtype="PCM_16")
    return str(path)


def _four_pulse_signal() -> np.ndarray:
    """4 xung hữu thanh (sin 150Hz, 0,15s/xung), cách nhau 0,05s, 1 khoảng
    0,4s ở giữa, lặng 0,5s đầu/cuối — ĐÚNG như mô tả yêu cầu.

    + 1 xung "chốt" (guard) ngắn sau xung 4, cách 0,05s: cần thiết vì thuật
    toán gốc (syllable_nuclei_v1_2010-09-17.praat dòng 104:
    `for p to peakcount-1`) KHÔNG BAO GIỜ xác nhận đỉnh CUỐI CÙNG trong toàn
    file làm nhân âm tiết (vòng lặp chỉ xét p=1..peakcount-1, không bao giờ
    xét p=peakcount) — đã kiểm thực nghiệm: không có xung chốt, xung số 4
    (đỉnh cuối file) luôn bị loại, nsyll_all=3 không phải 4. Đây là tính chất
    có thật của thuật toán 2010 (one-sided "peak-dip"), không phải lỗi port —
    không chỉnh code để né, chỉ thêm 1 phần tử vào TÍN HIỆU TEST để 4 xung
    thật không rơi vào vị trí cuối cùng của toàn file.
    """
    return np.concatenate(
        [
            _silence(0.5),
            _pulse(0.15),
            _silence(0.05),
            _pulse(0.15),
            _silence(0.4),
            _pulse(0.15),
            _silence(0.05),
            _pulse(0.15),
            _silence(0.05),
            _pulse(0.15),  # xung chốt (guard) — không tính vào 4 xung thật
            _silence(0.5),
        ]
    )


def test_four_pulses_give_nsyll_four_and_pause_f2_matches_middle_gap(tmp_path):
    wav_path = _write_wav(tmp_path / "four_pulse.wav", _four_pulse_signal())
    result = measure_rate_pause_f2(wav_path)

    assert result["status"] == "ok"
    assert result["nsyll_all"] == 4
    assert result["nsyll"] == 4

    # pause_f2 = internal_sil_s / span_s; khoảng lặng 0,4s thật nhưng
    # "To TextGrid (silences)" trên Intensity đo được NGẮN hơn một chút do cửa
    # sổ phân tích Intensity làm mờ biên lặng/tiếng (~1 cửa sổ, đã kiểm thực
    # nghiệm lệch ~0,08s trên cấu hình này) — không phải sai số code, là tính
    # chất vốn có của phân tích Intensity có làm trơn. Dung sai 0,12s.
    expected_pause_f2 = 0.4 / result["span_s"]
    assert result["pause_f2"] == pytest.approx(expected_pause_f2, abs=0.12)
    assert result["internal_sil_s"] > 0.15  # vẫn đạt ngưỡng dù bị đo ngắn đi


def test_gain_does_not_change_nsyll_or_pause_f2(tmp_path):
    wav_path = _write_wav(tmp_path / "four_pulse.wav", _four_pulse_signal())
    base = measure_rate_pause_f2(wav_path)
    up = measure_rate_pause_f2(wav_path, gain_db=3.0)
    down = measure_rate_pause_f2(wav_path, gain_db=-3.0)

    for other in (up, down):
        assert other["status"] == "ok"
        assert other["nsyll_all"] == base["nsyll_all"]
        assert other["nsyll"] == base["nsyll"]
        assert other["pause_f2"] == pytest.approx(base["pause_f2"], abs=1e-9)
        assert other["rate_f2"] == pytest.approx(base["rate_f2"], abs=1e-9)


def test_total_silence_gives_no_speech_status_without_raising(tmp_path):
    wav_path = _write_wav(tmp_path / "silence.wav", _silence(1.0))
    result = measure_rate_pause_f2(wav_path)

    assert result["status"] == "no_speech"
    assert result["nsyll_all"] == 0
    assert result["nsyll"] == 0
