"""Acoustic feature + threshold contracts cho src/perception (docs/module_interfaces.md, docs/ontology_design.md mục 1)."""

from dataclasses import dataclass


@dataclass
class AcousticFeatures:
    audio_id: str
    duration_sec: float
    sample_rate: int

    f0_mean: float
    f0_median: float
    f0_std: float
    voiced_fraction: float

    energy_mean: float  # RMS linear, không phải dB
    energy_std: float

    voiced_segment_count: int
    speaking_rate: float  # voiced_segment_count / duration_sec — proxy "voiced-segment-rate"

    num_pauses: int
    total_pause_duration: float
    mean_pause_duration: float
    max_pause_duration: float
    pause_ratio: float  # total_pause_duration / duration_sec


@dataclass
class Thresholds:
    f0_mean: float
    energy_mean: float
    speaking_rate: float
    pause_ratio: float
    dataset: str
    split: str
    n_samples: int
    fitted_at: str  # ISO date, vd "2026-09-27"
