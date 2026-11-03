"""Thống kê dùng chung cho K2/K4 (Phần B), P3 (Phần C), [P1-RATE] (Phần D).

Công thức Cramér's V hiệu chỉnh chệch đối chiếu với Bergsma (2013),
https://doi.org/10.1016/j.jkss.2012.10.002, công thức (bản thu gọn thường
dùng trong thực hành, xem mục C1 docs/specs/spec_viec2_K_P3_P1rate.md):

    phi2      = chi2 / n
    phi2_corr = max(0, phi2 - (k-1)(r-1)/(n-1))
    k_corr    = k - (k-1)^2/(n-1)
    r_corr    = r - (r-1)^2/(n-1)
    V_corr    = sqrt(phi2_corr / min(k_corr-1, r_corr-1))

Đã đối chiếu: bản gốc Bergsma (2013) trên Elsevier bị chặn truy cập (DOI
redirect về trang không có nội dung bài báo, WebFetch không đọc được).
Đối chiếu qua nguồn thứ cấp — mục "Bias correction" của trang Wikipedia
"Cramér's V" (dẫn Bergsma, 2013) — khớp đúng 4 bước trên (phi2_corr, k_corr,
r_corr, V_corr).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr


def cramers_v_corrected(table: pd.DataFrame | np.ndarray) -> float:
    """Cramér's V hiệu chỉnh chệch (Bergsma, 2013) trên bảng chéo r x k."""
    table = np.asarray(table, dtype=float)
    n = table.sum()
    r, k = table.shape
    chi2, _, _, _ = chi2_contingency(table, correction=False)

    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    k_corr = k - (k - 1) ** 2 / (n - 1)
    r_corr = r - (r - 1) ** 2 / (n - 1)

    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return 0.0
    return float(np.sqrt(phi2_corr / denom))


def bootstrap_ci(
    compute_stat: Callable[[pd.DataFrame], float],
    data: pd.DataFrame,
    cluster_col: str,
    n_boot: int = 1000,
    seed: int = 2026,
    ci: float = 0.95,
) -> dict:
    """CI bootstrap theo cụm `cluster_col` cho 1 thống kê bất kỳ trên `data`.

    Resample cụm (có lặp lại), ghép lại thành 1 bảng giả, tính compute_stat
    trên bảng đó. Trả {point, ci_low, ci_high, n_boot}.
    """
    rng = np.random.default_rng(seed)
    # Precompute 1 lần: tránh lọc lại toàn bảng (O(n)) cho mỗi cụm ở mỗi vòng bootstrap.
    cluster_frames = {c: g for c, g in data.groupby(cluster_col)}
    clusters = np.array(list(cluster_frames.keys()), dtype=object)
    point = compute_stat(data)

    stats = []
    for _ in range(n_boot):
        sampled_clusters = rng.choice(clusters, size=len(clusters), replace=True)
        resampled = pd.concat([cluster_frames[c] for c in sampled_clusters], ignore_index=True)
        stats.append(compute_stat(resampled))

    alpha = (1 - ci) / 2
    ci_low = float(np.quantile(stats, alpha))
    ci_high = float(np.quantile(stats, 1 - alpha))
    return {"point": point, "ci_low": ci_low, "ci_high": ci_high, "n_boot": n_boot}


def spearman_with_ci(
    x: Sequence[float],
    y: Sequence[float],
    cluster_ids: Optional[Sequence] = None,
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict:
    """Spearman rho + p-value trên toàn bộ dữ liệu, kèm 95% CI bootstrap.

    Nếu cluster_ids được cho, resample theo cụm (vd dialog_id); nếu không,
    resample theo từng điểm dữ liệu độc lập.
    """
    df = pd.DataFrame({"x": x, "y": y})
    if cluster_ids is not None:
        df["_cluster"] = np.asarray(cluster_ids)
        cluster_col = "_cluster"
    else:
        df["_cluster"] = np.arange(len(df))
        cluster_col = "_cluster"

    rho, pvalue = spearmanr(df["x"], df["y"])

    def _rho(d: pd.DataFrame) -> float:
        if d["x"].nunique() < 2 or d["y"].nunique() < 2:
            return np.nan
        r, _ = spearmanr(d["x"], d["y"])
        return r

    ci = bootstrap_ci(_rho, df, cluster_col=cluster_col, n_boot=n_boot, seed=seed)

    return {
        "rho": float(rho),
        "pvalue": float(pvalue),
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "n_boot": n_boot,
        "n": len(df),
    }
