"""Safeguard niêm phong test set (docs/specs/spec_iemocap_prep.md mục 3)."""


def check_test_seal(split: str, final_comparison: bool = False) -> None:
    """Raise nếu đánh giá trên split="test" mà chưa có cờ --final-comparison.

    Mọi hàm đánh giá nhận tham số `split` phải gọi hàm này trước khi tính
    metric, để không tính UA/recall/confusion/phân bố dự đoán trên Session 5
    trước khi chạy so sánh 3 hệ thống ở Tuần 8-9.
    """
    if split == "test" and not final_comparison:
        raise RuntimeError(
            "Test set (Session 5) đang niêm phong: không được tính metric trên "
            "split='test' trước khi chạy so sánh 3 hệ thống (Tuần 8-9). Truyền "
            "final_comparison=True (--final-comparison) nếu đây đúng là lần "
            "so sánh cuối."
        )
