"""Rule-threshold concept assignment (docs/ontology_design.md mục 1, data/DATA_CARD.md).

Concept token gán trực tiếp bằng so sánh raw feature với threshold (median tính trên
train, freeze cho val/test) — KHÔNG train classifier ở giai đoạn này.
"""

import statistics
from dataclasses import asdict
from datetime import date
from typing import Dict, List, Optional

import yaml

from knowledge.types import ConceptPrediction, ConceptToken
from perception.types import AcousticFeatures, Thresholds

_DEFAULT_THRESHOLDS_PATH = "experiments/configs/perception_thresholds.yaml"


def compute_speaker_f0_baseline(
    features: List[AcousticFeatures], speaker_ids: List[str]
) -> Dict[str, float]:
    """Baseline F0 riêng cho từng speaker = median f0_mean trên các utterance của speaker đó.

    Dùng để tách cao độ do đặc điểm sinh lý cá nhân (vd nam/nữ) ra khỏi tín hiệu
    arousal trước khi tokenize F0_HIGH/F0_LOW (memory 2026-11-10: global median
    confound với gender — nữ ~207.8Hz vs nam ~132.5Hz trung bình). Gọi hàm này độc
    lập trên train và trên test (mỗi speaker chỉ dùng chính utterance của họ để tự
    xác lập baseline, không dùng nhãn cảm xúc) — IEMOCAP chia split theo session nên
    speaker ở test không hề xuất hiện trong train.
    """
    if len(features) != len(speaker_ids):
        raise ValueError("features và speaker_ids phải cùng độ dài.")
    by_speaker: Dict[str, List[float]] = {}
    for feat, speaker_id in zip(features, speaker_ids):
        by_speaker.setdefault(speaker_id, []).append(feat.f0_mean)
    return {speaker_id: statistics.median(values) for speaker_id, values in by_speaker.items()}


def fit_thresholds(
    train_features: List[AcousticFeatures],
    dataset: str = "MELD",
    split: str = "train",
    speaker_ids: Optional[List[str]] = None,
    speaker_f0_baselines: Optional[Dict[str, float]] = None,
) -> Thresholds:
    """Threshold = median trên `train_features` cho từng dimension.

    Caller chịu trách nhiệm CHỈ truyền train split — hàm này không tự biết split nào
    (threshold fit trên train, freeze cho val/test, không tính lại — data/DATA_CARD.md).

    Truyền `speaker_ids` (cùng độ dài, cùng thứ tự với `train_features`) để bật chuẩn
    hoá F0 theo speaker: ngưỡng F0 sẽ fit trên ĐỘ LỆCH so với baseline từng speaker
    (`speaker_f0_baselines`, tự tính nếu không truyền sẵn) thay vì trên Hz thô.
    Không truyền `speaker_ids` giữ nguyên hành vi cũ (ngưỡng trên Hz thô, không chuẩn
    hoá) — các script/test chưa cập nhật vẫn chạy đúng như trước.
    """
    if not train_features:
        raise ValueError("train_features rỗng, không thể tính threshold.")

    speaker_normalized = speaker_ids is not None
    f0_dev_threshold = 0.0
    if speaker_normalized:
        if speaker_f0_baselines is None:
            speaker_f0_baselines = compute_speaker_f0_baseline(train_features, speaker_ids)
        f0_devs = [
            feat.f0_mean - speaker_f0_baselines[speaker_id]
            for feat, speaker_id in zip(train_features, speaker_ids)
        ]
        f0_dev_threshold = statistics.median(f0_devs)

    return Thresholds(
        f0_mean=statistics.median(f.f0_mean for f in train_features),
        energy_mean=statistics.median(f.energy_mean for f in train_features),
        speaking_rate=statistics.median(f.speaking_rate for f in train_features),
        pause_ratio=statistics.median(f.pause_ratio for f in train_features),
        dataset=dataset,
        split=split,
        n_samples=len(train_features),
        fitted_at=date.today().isoformat(),
        speaker_normalized=speaker_normalized,
        f0_dev_threshold=f0_dev_threshold,
    )


def save_thresholds(thresholds: Thresholds, path: str = _DEFAULT_THRESHOLDS_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(thresholds), f, sort_keys=False, allow_unicode=True)


def load_thresholds(path: str = _DEFAULT_THRESHOLDS_PATH) -> Thresholds:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Thresholds(**data)


def predict_concepts(
    features: AcousticFeatures,
    thresholds: Optional[Thresholds] = None,
    speaker_f0_baseline: Optional[float] = None,
) -> ConceptPrediction:
    """Contract src/perception (docs/module_interfaces.md).

    `thresholds=None` load threshold đã freeze từ `_DEFAULT_THRESHOLDS_PATH` — threshold là
    artifact tính 1 lần trên train và lưu ra đĩa, không phải input runtime bắt buộc của caller.
    Mỗi dimension emit ĐÚNG 1 token, giá trị bằng threshold rơi về phía HIGH/FAST/LONG
    (docs/ontology_design.md mục 1: contract "đúng 1 token, không 0 không 2" cho perception).

    `speaker_f0_baseline` = baseline F0 (median) riêng của speaker chứa utterance này
    (từ `compute_speaker_f0_baseline`). Chỉ có hiệu lực khi `thresholds.speaker_normalized`
    là True; khi đó F0_HIGH/F0_LOW so sánh ĐỘ LỆCH `f0_mean - speaker_f0_baseline` với
    `thresholds.f0_dev_threshold`, không so Hz thô — tránh nhầm cao độ sinh lý (nam/nữ)
    thành tín hiệu arousal. Nếu speaker chưa có baseline (speaker mới / không truyền),
    rơi về hành vi cũ: so Hz thô với `thresholds.f0_mean`.
    """
    if thresholds is None:
        thresholds = load_thresholds(_DEFAULT_THRESHOLDS_PATH)

    if thresholds.speaker_normalized and speaker_f0_baseline is not None:
        f0_signal = features.f0_mean - speaker_f0_baseline
        f0_cutoff = thresholds.f0_dev_threshold
    else:
        f0_signal = features.f0_mean
        f0_cutoff = thresholds.f0_mean

    concepts = [
        ConceptToken(
            name="F0_HIGH" if f0_signal >= f0_cutoff else "F0_LOW",
            confidence=1.0,
        ),
        ConceptToken(
            name="ENERGY_HIGH" if features.energy_mean >= thresholds.energy_mean else "ENERGY_LOW",
            confidence=1.0,
        ),
        ConceptToken(
            name="RATE_FAST" if features.speaking_rate >= thresholds.speaking_rate else "RATE_SLOW",
            confidence=1.0,
        ),
        ConceptToken(
            name="PAUSE_LONG" if features.pause_ratio >= thresholds.pause_ratio else "PAUSE_SHORT",
            confidence=1.0,
        ),
    ]
    return ConceptPrediction(audio_id=features.audio_id, concepts=concepts)
