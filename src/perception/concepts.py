"""Rule-threshold concept assignment (docs/ontology_design.md mục 1, data/DATA_CARD.md).

Concept token gán trực tiếp bằng so sánh raw feature với threshold (median tính trên
train, freeze cho val/test) — KHÔNG train classifier ở giai đoạn này.
"""

import statistics
from dataclasses import asdict
from datetime import date
from typing import List, Optional

import yaml

from knowledge.types import ConceptPrediction, ConceptToken
from perception.types import AcousticFeatures, Thresholds

_DEFAULT_THRESHOLDS_PATH = "experiments/configs/perception_thresholds.yaml"


def fit_thresholds(train_features: List[AcousticFeatures], dataset: str = "MELD", split: str = "train") -> Thresholds:
    """Threshold = median trên `train_features` cho từng dimension.

    Caller chịu trách nhiệm CHỈ truyền train split — hàm này không tự biết split nào
    (threshold fit trên train, freeze cho val/test, không tính lại — data/DATA_CARD.md).
    """
    if not train_features:
        raise ValueError("train_features rỗng, không thể tính threshold.")

    return Thresholds(
        f0_mean=statistics.median(f.f0_mean for f in train_features),
        energy_mean=statistics.median(f.energy_mean for f in train_features),
        speaking_rate=statistics.median(f.speaking_rate for f in train_features),
        pause_ratio=statistics.median(f.pause_ratio for f in train_features),
        dataset=dataset,
        split=split,
        n_samples=len(train_features),
        fitted_at=date.today().isoformat(),
    )


def save_thresholds(thresholds: Thresholds, path: str = _DEFAULT_THRESHOLDS_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(thresholds), f, sort_keys=False, allow_unicode=True)


def load_thresholds(path: str = _DEFAULT_THRESHOLDS_PATH) -> Thresholds:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Thresholds(**data)


def predict_concepts(features: AcousticFeatures, thresholds: Optional[Thresholds] = None) -> ConceptPrediction:
    """Contract src/perception (docs/module_interfaces.md).

    `thresholds=None` load threshold đã freeze từ `_DEFAULT_THRESHOLDS_PATH` — threshold là
    artifact tính 1 lần trên train và lưu ra đĩa, không phải input runtime bắt buộc của caller.
    Mỗi dimension emit ĐÚNG 1 token, giá trị bằng threshold rơi về phía HIGH/FAST/LONG
    (docs/ontology_design.md mục 1: contract "đúng 1 token, không 0 không 2" cho perception).
    """
    if thresholds is None:
        thresholds = load_thresholds(_DEFAULT_THRESHOLDS_PATH)

    concepts = [
        ConceptToken(
            name="F0_HIGH" if features.f0_mean >= thresholds.f0_mean else "F0_LOW",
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
