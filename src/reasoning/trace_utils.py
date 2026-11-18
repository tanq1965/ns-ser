"""Trace tối thiểu — chuỗi suy diễn ngược từ kết luận (docs/decisions.md entry
"2026-11-18 — Trace tối thiểu theo chuỗi suy diễn").

Hàm MỚI, hậu xử lý trace đã có sẵn sau khi `reasoning.infer()` trả về —
KHÔNG đổi `infer()`, KHÔNG đổi `EmotionPrediction.trace` (đầy đủ), KHÔNG đổi
dự đoán. `src/reasoning/reasoning.py:43` (`matched_premise = [p for p in
premise if p in facts]`) đã luôn ghi đúng tiền đề THỰC SỰ khớp cho cả luật
`all` và `threshold` — trace tối thiểu chỉ LỌC BƯỚC, không đổi nội dung
`premise` của từng bước.
"""

from __future__ import annotations

from typing import List, Optional

from knowledge.kg import KnowledgeGraph
from knowledge.types import TraceStep


def minimal_trace(trace: List[TraceStep], conclusion: Optional[str]) -> List[TraceStep]:
    """Chuỗi suy diễn tối thiểu dẫn tới `conclusion` (thường là
    `EmotionPrediction.emotion`), giữ nguyên thứ tự xuất hiện trong `trace`
    đầy đủ. Duyệt `trace` NGƯỢC: 1 bước được giữ khi `conclusion` của nó nằm
    trong tập "đang cần" (khởi tạo = {conclusion mục tiêu}); khi giữ, gộp
    `premise` của bước đó vào tập "đang cần" (tiền đề là token đầu vào thì
    không khớp bước nào, chỉ là lá của chuỗi).

    `conclusion=None` (no_match, reasoning.py:83-90): không có kết luận cảm
    xúc nào để truy ngược — trả về nguyên `trace` (thường chỉ có 1 bước
    sentinel rule_id="none").
    """
    if conclusion is None:
        return list(trace)

    needed = {conclusion}
    keep_indices = set()
    for i in range(len(trace) - 1, -1, -1):
        step = trace[i]
        if step.conclusion in needed:
            keep_indices.add(i)
            needed.update(step.premise)

    return [trace[i] for i in sorted(keep_indices)]


def format_minimal_trace(steps: List[TraceStep], kg: KnowledgeGraph) -> str:
    """In trace (thường là trace tối thiểu) dạng đọc được, ví dụ:
    "F0_HIGH + ENERGY_HIGH (2/3, cần 2) → HIGH_AROUSAL; HIGH_AROUSAL + ENERGY_TOP_TERTILE → ANGER".
    Luật `threshold` ghi thêm "(n khớp/tổng tiền đề khai báo, cần min_matches)"
    — SỐ THỰC TẾ lấy từ `kg`, không ghi cứng."""
    parts = []
    for step in steps:
        premise_str = " + ".join(step.premise) if step.premise else "(không tiền đề)"
        node_data = kg.nodes[step.rule_id] if step.rule_id in kg.nodes else None
        if node_data is not None and node_data.get("type") == "threshold":
            total_premise = len(
                [u for u, _, d in kg.in_edges(step.rule_id, data=True) if d.get("relation") == "premise"]
            )
            min_matches = node_data.get("min_matches")
            premise_str += f" ({len(step.premise)}/{total_premise}, cần {min_matches})"
        parts.append(f"{premise_str} → {step.conclusion}")
    return "; ".join(parts)
