import os

from perception.datasets.iemocap_vad import load_vad_labels, parse_emo_evaluation_vad

_SAMPLE_FILE_CONTENT = """\
% [START_TIME - END_TIME] TURN_NAME EMOTION [V, A, D]

[6.2901 - 8.2357]\tSes01F_impro01_F000\tneu\t[2.5000, 2.5000, 2.5000]
C-E2:\tNeutral;\t()
C-E3:\tNeutral;\t()
A-E3:\tval 3; act 2; dom  2;\t()
A-E4:\tval 2; act 3; dom  3;\t(mildly aggravated but staying polite, attitude)

[10.0100 - 11.3925]\tSes01F_impro01_F001\tang\t[1.5000, 4.5000, 4.0000]
C-E2:\tAnger;\t()
A-E3:\tval 1; act 5; dom 4;\t()
"""


def _write_sample_file(path) -> str:
    path.write_text(_SAMPLE_FILE_CONTENT, encoding="utf-8")
    return str(path)


def test_parse_emo_evaluation_vad_extracts_consensus_triples(tmp_path):
    file_path = _write_sample_file(tmp_path / "Ses01F_impro01.txt")

    labels = parse_emo_evaluation_vad(file_path)

    assert labels == {
        "Ses01F_impro01_F000": (2.5, 2.5, 2.5),
        "Ses01F_impro01_F001": (1.5, 4.5, 4.0),
    }


def test_parse_emo_evaluation_vad_ignores_per_annotator_detail_lines(tmp_path):
    file_path = _write_sample_file(tmp_path / "Ses01F_impro01.txt")

    labels = parse_emo_evaluation_vad(file_path)

    # Chỉ 2 dòng tiêu đề "[start - end]..." khớp, không lẫn dòng "A-E3:"/"C-E2:".
    assert len(labels) == 2


def test_load_vad_labels_merges_all_sessions(tmp_path):
    session1_dir = tmp_path / "Session1" / "dialog" / "EmoEvaluation"
    session1_dir.mkdir(parents=True)
    _write_sample_file(session1_dir / "Ses01F_impro01.txt")

    session2_dir = tmp_path / "Session2" / "dialog" / "EmoEvaluation"
    session2_dir.mkdir(parents=True)
    (session2_dir / "Ses02F_impro01.txt").write_text(
        "[0.0 - 1.0]\tSes02F_impro01_F000\tneu\t[3.0000, 3.0000, 3.0000]\n",
        encoding="utf-8",
    )

    labels = load_vad_labels(str(tmp_path))

    assert labels["Ses01F_impro01_F000"] == (2.5, 2.5, 2.5)
    assert labels["Ses02F_impro01_F000"] == (3.0, 3.0, 3.0)
    assert len(labels) == 3


def test_load_vad_labels_empty_dir_returns_empty_dict(tmp_path):
    assert load_vad_labels(str(tmp_path)) == {}
