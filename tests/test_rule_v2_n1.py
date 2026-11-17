import itertools
import os
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from knowledge.kg import load_kg  # noqa: E402
from knowledge.types import ConceptPrediction, ConceptToken  # noqa: E402
from reasoning.reasoning import infer  # noqa: E402

VARIANTS = ["r2a", "r2a_prime", "r2b_on_a", "r2b_on_a_prime", "r2c_on_b_a_prime", "r2c_on_b_a"]


def _make_concepts(f0: int, energy: int, rate: int, pause: int, energy_top3: int) -> ConceptPrediction:
    names = [
        "F0_HIGH" if f0 else "F0_LOW",
        "ENERGY_HIGH" if energy else "ENERGY_LOW",
        "RATE_FAST" if rate else "RATE_SLOW",
        "PAUSE_LONG" if pause else "PAUSE_SHORT",
        "ENERGY_TOP_TERTILE" if energy_top3 else "ENERGY_LOWER_TERTILES",
    ]
    return ConceptPrediction(audio_id="test", concepts=[ConceptToken(n, 1.0) for n in names])


def _expected_label(variant: str, f0: int, energy: int, rate: int, pause: int, energy_top3: int) -> str:
    """Nguồn sự thật ĐỘC LẬP (viết tay theo đúng định nghĩa prose của entry
    nấc 1, docs/decisions.md:548-553), KHÔNG gọi infer()."""
    k = f0 + energy + rate
    pause_long = bool(pause)

    if variant == "r2a":
        if k == 3:
            return "ANGER"
        if k == 0:
            return "SAD"
        return "NEUTRAL"

    if variant == "r2a_prime":
        if k >= 2:
            return "ANGER"
        if k == 0:
            return "SAD"
        return "NEUTRAL"

    if variant == "r2b_on_a":
        if k == 3:
            return "ANGER" if energy_top3 else "HAPPY"
        if k == 0:
            return "SAD"
        return "NEUTRAL"

    if variant == "r2b_on_a_prime":
        if k >= 2:
            return "ANGER" if energy_top3 else "HAPPY"
        if k == 0:
            return "SAD"
        return "NEUTRAL"

    if variant == "r2c_on_b_a_prime":
        if k >= 2:
            return "ANGER" if energy_top3 else "HAPPY"
        if k == 0:
            return "SAD" if pause_long else "NEUTRAL"
        return "NEUTRAL"

    if variant == "r2c_on_b_a":
        if k == 3:
            return "ANGER" if energy_top3 else "HAPPY"
        if k == 0:
            return "SAD" if pause_long else "NEUTRAL"
        return "NEUTRAL"

    raise ValueError(variant)


@pytest.fixture(scope="module")
def kgs():
    return {v: load_kg(str(REPO_ROOT / "knowledge" / "v2" / v)) for v in VARIANTS}


ALL_COMBOS = list(itertools.product((0, 1), (0, 1), (0, 1), (0, 1), (0, 1)))  # f0,energy,rate,pause,energy_top3


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("combo", ALL_COMBOS)
def test_rule_set_matches_truth_table(kgs, variant, combo):
    f0, energy, rate, pause, energy_top3 = combo
    expected = _expected_label(variant, f0, energy, rate, pause, energy_top3)
    result = infer(_make_concepts(f0, energy, rate, pause, energy_top3), kgs[variant])
    assert result.emotion == expected, (
        f"{variant} combo={combo}: expected {expected}, got {result.emotion}, trace={result.trace}"
    )


@pytest.mark.parametrize("variant", VARIANTS)
def test_trace_contains_fired_rules(kgs, variant):
    result = infer(_make_concepts(1, 1, 1, 0, 1), kgs[variant])  # k=3, pause short, energy top3 -> ANGER
    assert result.trace is not None and len(result.trace) > 0
    rule_ids = [step.rule_id for step in result.trace]
    conclusions = [step.conclusion for step in result.trace]
    assert "ANGER" in conclusions
    # phai co it nhat 1 buoc trung gian (arousal) truoc ket luan cuoi cung
    assert any(c != "ANGER" for c in conclusions), f"{variant}: trace thieu buoc trung gian: {rule_ids}"


@pytest.mark.parametrize("variant", VARIANTS)
def test_no_runtime_conflict_across_all_combos(kgs, variant):
    """Khong to hop nao lam >1 emotion fact noi len cung luc (RuntimeError)."""
    for f0, energy, rate, pause, energy_top3 in ALL_COMBOS:
        infer(_make_concepts(f0, energy, rate, pause, energy_top3), kgs[variant])  # khong raise


# --- bo sung 2: dong bo ontology + arousal giua cac bien the, va voi v1 ---


def _load_yaml(path: Path):
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_all_v2_ontologies_are_identical():
    ontologies = [_load_yaml(REPO_ROOT / "knowledge" / "v2" / v / "ontology.yaml") for v in VARIANTS]
    first = ontologies[0]
    for ont, variant in zip(ontologies[1:], VARIANTS[1:]):
        assert ont == first, f"ontology.yaml của {variant} khác {VARIANTS[0]}"


def test_v2_ontology_is_superset_of_v1():
    v1 = _load_yaml(REPO_ROOT / "knowledge" / "ontology.yaml")
    v2 = _load_yaml(REPO_ROOT / "knowledge" / "v2" / "r2a" / "ontology.yaml")
    for key in ("acoustic_concepts", "intermediate_concepts", "emotions"):
        assert set(v1[key]).issubset(set(v2[key])), f"v2 thiếu concept {key} của v1"


def test_v2_arousal_rules_identical_to_v1():
    v1_rules = _load_yaml(REPO_ROOT / "knowledge" / "rules" / "arousal.yaml")
    for variant in VARIANTS:
        v2_rules = _load_yaml(REPO_ROOT / "knowledge" / "v2" / variant / "rules" / "arousal_v2.yaml")
        assert v2_rules == v1_rules, f"arousal_v2.yaml của {variant} khác knowledge/rules/arousal.yaml"


def test_all_v2_arousal_extended_identical():
    extended = [
        _load_yaml(REPO_ROOT / "knowledge" / "v2" / v / "rules" / "arousal_extended.yaml") for v in VARIANTS
    ]
    first = extended[0]
    for ext, variant in zip(extended[1:], VARIANTS[1:]):
        assert ext == first, f"arousal_extended.yaml của {variant} khác {VARIANTS[0]}"


# --- bo sung 3: khong pha v1, load_kg khong doc de quy ---


def test_load_kg_v1_unaffected_by_v2_directory():
    kg = load_kg(str(REPO_ROOT / "knowledge"))
    n_rules = sum(1 for _, d in kg.nodes(data=True) if d.get("kind") == "rule")
    n_concepts = sum(1 for _, d in kg.nodes(data=True) if d.get("kind") != "rule")
    # v1 nguyen ban: 2 rule arousal.yaml + 4 rule emotion.yaml = 6; concept: 8 acoustic + 2 intermediate + 4 emotion = 14
    assert n_rules == 6, f"so luat v1 doi sau khi them knowledge/v2/: {n_rules}"
    assert n_concepts == 14, f"so concept v1 doi sau khi them knowledge/v2/: {n_concepts}"


def test_load_kg_glob_is_not_recursive():
    """src/kg.py: glob.glob(os.path.join(rules_dir, '*.yaml')) — pattern 1 cap,
    khong 'recursive=True', khong '**' — xac nhan truc tiep qua glob thu that
    tren chinh thu muc knowledge/rules (co knowledge/v2/ la thu muc anh em,
    khong phai con cua knowledge/rules)."""
    import glob

    rules_dir = str(REPO_ROOT / "knowledge" / "rules")
    found = sorted(glob.glob(os.path.join(rules_dir, "*.yaml")))
    found_names = [os.path.basename(f) for f in found]
    assert found_names == ["arousal.yaml", "emotion.yaml"], found_names
    # knowledge/v2/ nam ngoai knowledge/rules/, glob khong the vo tinh khop no
    assert not any("v2" in f for f in found)
