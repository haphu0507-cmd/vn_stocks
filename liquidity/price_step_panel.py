"""
Reusable FireAnt-style dark-mode Price Step Distribution panel component
(Giá | Tổng | Stacked Horizontal Bar [Mua / Bán / Không xác định] | %)
with instant client-side sorting, Top-N filtering, hover tooltips,
and metric switching (KL / Tiền / Lệnh) for Phiên, Tuần, and Tháng.
"""

from __future__ import annotations

import json
from typing import List, Optional

import numpy as np
import pandas as pd
import streamlit.components.v1 as components


def _safe_float(val, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (np.isnan(f) or np.isinf(f)) else f
    except Exception:
        return default


def _price_color_hex(
    price: float,
    ref_price: Optional[float] = None,
    ceiling: Optional[float] = None,
    floor: Optional[float] = None,
) -> str:
    """Vietnamese equity color coding (Trần / Tăng / Tham chiếu / Giảm / Sàn)."""
    if ceiling is not None and ceiling > 0 and abs(price - ceiling) < 1e-4:
        return "#c061ff"  # Tím - Trần
    if floor is not None and floor > 0 and abs(price - floor) < 1e-4:
        return "#00e5ff"  # Xanh lơ - Sàn
    if ref_price is None or ref_price <= 0:
        return "#f5c242"  # Vàng - Không có TC
    if price > ref_price + 1e-4:
        return "#00c875"  # Xanh lá - Tăng
    if price < ref_price - 1e-4:
        return "#f23645"  # Đỏ - Giảm
    return "#f5c242"      # Vàng - Tham chiếu


def build_panel_payload(
    profile_df: pd.DataFrame,
    summary: Optional[dict],
    symbol: str,
    period_label: str,
    date_label: str = "",
    ref_price: Optional[float] = None,
    ceiling: Optional[float] = None,
    floor: Optional[float] = None,
    source_note: str = "",
    warning_note: str = "",
    default_top_n: int = 10,
) -> dict:
    """
    Convert a price-level profile DataFrame (from compute_volume_profile_metrics or
    load_period_price_depth) into a JSON-serializable payload for the HTML widget.
    """
    sym = str(symbol).upper().strip()
    ref_p = _safe_float(ref_price, 0.0) if ref_price is not None else 0.0
    ceil_p = _safe_float(ceiling, 0.0) if ceiling is not None else 0.0
    floor_p = _safe_float(floor, 0.0) if floor is not None else 0.0

    if profile_df is None or profile_df.empty:
        return {
            "symbol": sym,
            "periodLabel": period_label,
            "dateLabel": date_label,
            "sourceNote": source_note,
            "warningNote": warning_note or "Chưa có dữ liệu khớp lệnh cho kỳ này.",
            "refPrice": ref_p,
            "ceiling": ceil_p,
            "floor": floor_p,
            "defaultTopN": default_top_n,
            "totals": {
                "vol": {"total": 0, "buy": 0, "sell": 0, "other": 0},
                "val": {"total": 0, "buy": 0, "sell": 0, "other": 0},
                "ord": {"total": 0, "buy": 0, "sell": 0, "other": 0},
            },
            "rows": [],
            "pocPrice": None,
            "orderSplitAvailable": False,
        }

    df = profile_df.copy()
    for col in [
        "price",
        "buy_volume",
        "sell_volume",
        "other_volume",
        "total_volume",
        "buy_value_vnd",
        "sell_value_vnd",
        "other_value_vnd",
        "total_value_vnd",
        "buy_trade_count",
        "sell_trade_count",
        "other_trade_count",
        "trade_count",
    ]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Ensure totals match components when missing
    sum_vol = df["buy_volume"] + df["sell_volume"] + df["other_volume"]
    df["total_volume"] = np.where(df["total_volume"] > 0, df["total_volume"], sum_vol)
    price_vnd = df["price"] * 1000.0
    df["buy_value_vnd"] = np.where(df["buy_value_vnd"] > 0, df["buy_value_vnd"], price_vnd * df["buy_volume"])
    df["sell_value_vnd"] = np.where(df["sell_value_vnd"] > 0, df["sell_value_vnd"], price_vnd * df["sell_volume"])
    df["other_value_vnd"] = np.where(df["other_value_vnd"] > 0, df["other_value_vnd"], price_vnd * df["other_volume"])
    sum_val = df["buy_value_vnd"] + df["sell_value_vnd"] + df["other_value_vnd"]
    df["total_value_vnd"] = np.where(df["total_value_vnd"] > 0, df["total_value_vnd"], sum_val)
    sum_ord = df["buy_trade_count"] + df["sell_trade_count"] + df["other_trade_count"]
    df["trade_count"] = np.where(df["trade_count"] > 0, df["trade_count"], sum_ord)

    df = df[df["total_volume"] > 0].copy()

    tot_vol = float(df["total_volume"].sum())
    tot_buy_vol = float(df["buy_volume"].sum())
    tot_sell_vol = float(df["sell_volume"].sum())
    tot_other_vol = float(df["other_volume"].sum())

    tot_val = float(df["total_value_vnd"].sum())
    tot_buy_val = float(df["buy_value_vnd"].sum())
    tot_sell_val = float(df["sell_value_vnd"].sum())
    tot_other_val = float(df["other_value_vnd"].sum())

    tot_ord = float(df["trade_count"].sum())
    tot_buy_ord = float(df["buy_trade_count"].sum())
    tot_sell_ord = float(df["sell_trade_count"].sum())
    tot_other_ord = float(df["other_trade_count"].sum())
    order_split_ok = (tot_buy_ord + tot_sell_ord) > 0

    poc_price = None
    if not df.empty:
        poc_idx = df["total_volume"].idxmax()
        poc_price = round(float(df.loc[poc_idx, "price"]), 3)
    if summary and summary.get("poc_price") is not None:
        poc_price = round(_safe_float(summary["poc_price"], poc_price or 0.0), 3)

    # Compute Value Area membership if not already provided
    if "in_value_area" in df.columns:
        in_va_flags = df["in_value_area"].fillna(False).astype(bool).to_dict()
    else:
        in_va_flags = {}
        if not df.empty:
            df_va = df.sort_values("price", ascending=True).reset_index()
            tot_v = float(df_va["total_volume"].sum())
            p_idx = int(df_va["total_volume"].idxmax())
            va_set = {p_idx}
            va_acc = float(df_va.loc[p_idx, "total_volume"])
            lo, hi = p_idx - 1, p_idx + 1
            n_r = len(df_va)
            while va_acc < tot_v * 0.70 and (lo >= 0 or hi < n_r):
                lv = float(df_va.loc[lo, "total_volume"]) if lo >= 0 else -1.0
                hv = float(df_va.loc[hi, "total_volume"]) if hi < n_r else -1.0
                if hv >= lv:
                    va_set.add(hi)
                    va_acc += max(hv, 0.0)
                    hi += 1
                else:
                    va_set.add(lo)
                    va_acc += max(lv, 0.0)
                    lo -= 1
            for i_pos, orig_idx in enumerate(df_va["index"]):
                in_va_flags[orig_idx] = i_pos in va_set

    rows: List[dict] = []
    for row_idx, r in df.iterrows():
        p = round(_safe_float(r["price"]), 3)
        color = _price_color_hex(
            p,
            ref_price=ref_p if ref_p > 0 else None,
            ceiling=ceil_p if ceil_p > 0 else None,
            floor=floor_p if floor_p > 0 else None,
        )
        rows.append(
            {
                "price": p,
                "color": color,
                "isPoc": (poc_price is not None and abs(p - poc_price) < 1e-4),
                "inValueArea": bool(in_va_flags.get(row_idx, False)),
                "vol": {
                    "total": _safe_float(r["total_volume"]),
                    "buy": _safe_float(r["buy_volume"]),
                    "sell": _safe_float(r["sell_volume"]),
                    "other": _safe_float(r["other_volume"]),
                },
                "val": {
                    "total": _safe_float(r["total_value_vnd"]),
                    "buy": _safe_float(r["buy_value_vnd"]),
                    "sell": _safe_float(r["sell_value_vnd"]),
                    "other": _safe_float(r["other_value_vnd"]),
                },
                "ord": {
                    "total": _safe_float(r["trade_count"]),
                    "buy": _safe_float(r["buy_trade_count"]),
                    "sell": _safe_float(r["sell_trade_count"]),
                    "other": _safe_float(r["other_trade_count"]),
                },
            }
        )

    return {
        "symbol": sym,
        "periodLabel": period_label,
        "dateLabel": date_label or (summary.get("date_range_label", "") if summary else ""),
        "sourceNote": source_note,
        "warningNote": warning_note,
        "refPrice": ref_p,
        "ceiling": ceil_p,
        "floor": floor_p,
        "defaultTopN": default_top_n,
        "sessionsIncluded": int(summary.get("sessions_included", 1)) if summary else 1,
        "totals": {
            "vol": {"total": tot_vol, "buy": tot_buy_vol, "sell": tot_sell_vol, "other": tot_other_vol},
            "val": {"total": tot_val, "buy": tot_buy_val, "sell": tot_sell_val, "other": tot_other_val},
            "ord": {"total": tot_ord, "buy": tot_buy_ord, "sell": tot_sell_ord, "other": tot_other_ord},
        },
        "rows": rows,
        "pocPrice": poc_price,
        "orderSplitAvailable": order_split_ok,
    }


def _json_for_script(obj) -> str:
    """Safely embed JSON inside a <script> block."""
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def render_price_step_panels_html(
    panels: List[dict],
    height: Optional[int] = None,
    compact_header: bool = False,
) -> None:
    """
    Render one or more FireAnt-style price step distribution cards side-by-side
    in a single responsive HTML/JS iframe via st.components.v1.html.

    If len(panels) == 1: single full-width card.
    If len(panels) == 3: 3-column grid (Phiên | Tuần | Tháng).
    """
    n_panels = max(len(panels), 1)
    if height is None:
        max_rows = 0
        for p in panels:
            d_n = int(p.get("defaultTopN", 10))
            r_len = len(p.get("rows", []))
            max_rows = max(max_rows, min(r_len, d_n) if d_n > 0 else min(r_len, 16))
        max_rows = max(max_rows, 6)
        base_pad = 225 if n_panels >= 3 else 195
        height = base_pad + max_rows * 34

    payload_js = _json_for_script(panels)
    grid_cols = (
        "repeat(3, minmax(0, 1fr))"
        if n_panels == 3
        else (f"repeat({n_panels}, minmax(0, 1fr))" if n_panels > 1 else "minmax(0, 1fr)")
    )
    title_font = "13px" if compact_header else "14px"

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    color: #e6e8ee;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Arial, sans-serif;
    font-size: 13px;
    line-height: 1.3;
    overflow-x: hidden;
  }}
  .grid {{
    display: grid;
    grid-template-columns: {grid_cols};
    gap: 12px;
    align-items: start;
  }}
  @media (max-width: 980px) {{
    .grid {{ grid-template-columns: minmax(0, 1fr); }}
  }}
  .card {{
    background: #1b1d24;
    border: 1px solid #2c303a;
    border-radius: 6px;
    overflow: hidden;
    position: relative;
  }}
  .card-title-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 7px 12px;
    background: #16181f;
    border-bottom: 1px solid #262934;
    gap: 6px;
  }}
  .card-title-left {{
    display: flex;
    align-items: center;
    gap: 6px;
    min-width: 0;
  }}
  .sym-badge {{
    font-weight: 700;
    font-size: {title_font};
    color: #f8fafc;
    letter-spacing: 0.3px;
  }}
  .period-pill {{
    font-size: 11px;
    font-weight: 600;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.14);
    border: 1px solid rgba(56, 189, 248, 0.32);
    border-radius: 4px;
    padding: 1px 6px;
    white-space: nowrap;
  }}
  .date-lbl {{
    font-size: 11px;
    color: #8b95a5;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .metric-toggle {{
    display: inline-flex;
    background: #232630;
    border: 1px solid #303442;
    border-radius: 4px;
    overflow: hidden;
    flex-shrink: 0;
  }}
  .metric-toggle button {{
    background: transparent;
    color: #9aa3b2;
    border: none;
    padding: 2px 7px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, color 0.12s;
  }}
  .metric-toggle button:hover {{
    color: #f1f5f9;
  }}
  .metric-toggle button.active {{
    background: #334155;
    color: #f8fafc;
  }}
  /* Top summary row matching screenshot: KL: 5,528.5K  M: 1,358.9K  B: 4,169.6K */
  .summary-row {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding: 10px 12px;
    background: #1b1d24;
    border-bottom: 1px solid #2b2f3a;
    font-variant-numeric: tabular-nums;
    font-size: 14px;
    font-weight: 600;
  }}
  .sum-item {{
    display: inline-flex;
    align-items: baseline;
    gap: 4px;
    white-space: nowrap;
  }}
  .sum-lbl {{ color: #d1d5db; font-weight: 600; }}
  .sum-val-tot {{ color: #f1f5f9; }}
  .sum-val-buy {{ color: #00c474; }}
  .sum-val-sell {{ color: #f23645; }}
  .sum-val-other {{ color: #94a3b8; font-size: 12px; font-weight: 500; }}

  /* Legend & Top-N selector row */
  .legend-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 12px;
    gap: 8px;
    background: #1b1d24;
  }}
  .legend-items {{
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 12px;
    color: #cbd5e1;
  }}
  .lg-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    white-space: nowrap;
  }}
  .sq {{
    width: 10px;
    height: 10px;
    border-radius: 1px;
    display: inline-block;
    flex-shrink: 0;
  }}
  .sq-buy {{ background: #00a86b; }}
  .sq-sell {{ background: #dc2638; }}
  .sq-other {{ background: #8e97a6; }}
  .topn-select {{
    background: #1b1d24;
    color: #e6e8ee;
    border: 1px solid transparent;
    border-radius: 4px;
    font-size: 13px;
    font-weight: 600;
    padding: 2px 4px;
    cursor: pointer;
    outline: none;
  }}
  .topn-select:hover, .topn-select:focus {{
    border-color: #3a3f4e;
    background: #232630;
  }}
  .topn-select option {{
    background: #1b1d24;
    color: #e6e8ee;
  }}

  /* Table Header */
  .tbl-head {{
    display: grid;
    grid-template-columns: 64px 72px minmax(60px, 1fr) 50px;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    background: #252831;
    border-radius: 4px 4px 0 0;
    font-size: 12.5px;
    font-weight: 600;
    color: #cbd5e1;
    user-select: none;
  }}
  .sort-btn {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
    cursor: pointer;
    color: #d1d5db;
    background: transparent;
    border: none;
    font: inherit;
    padding: 0;
  }}
  .sort-btn:hover {{ color: #ffffff; }}
  .sort-arrows {{
    display: inline-flex;
    flex-direction: column;
    font-size: 7px;
    line-height: 0.9;
    margin-left: 1px;
  }}
  .arr {{ color: #525866; }}
  .arr.active {{ color: #f23645; }}
  .hdr-pct {{ text-align: right; }}

  /* Rows container */
  .rows-wrap {{
    max-height: 410px;
    overflow-y: auto;
    scrollbar-width: thin;
    scrollbar-color: #383c4a #1b1d24;
  }}
  .rows-wrap::-webkit-scrollbar {{ width: 5px; }}
  .rows-wrap::-webkit-scrollbar-track {{ background: #1b1d24; }}
  .rows-wrap::-webkit-scrollbar-thumb {{ background: #383c4a; border-radius: 3px; }}

  .data-row {{
    display: grid;
    grid-template-columns: 64px 72px minmax(60px, 1fr) 50px;
    align-items: center;
    gap: 6px;
    padding: 7px 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.03);
    font-variant-numeric: tabular-nums;
    font-size: 13.5px;
    transition: background 0.1s;
    cursor: default;
  }}
  .data-row:hover {{
    background: #252834;
  }}
  .data-row.poc-row {{
    background: rgba(245, 194, 66, 0.05);
  }}
  .data-row.poc-row:hover {{
    background: rgba(245, 194, 66, 0.11);
  }}
  .col-price {{
    font-weight: 500;
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }}
  .poc-dot {{
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: #f5c242;
    display: inline-block;
    flex-shrink: 0;
  }}
  .col-total {{
    color: #e6e8ee;
    font-weight: 500;
    text-align: left;
    white-space: nowrap;
  }}
  .col-bar {{
    display: flex;
    align-items: center;
    height: 18px;
    width: 100%;
    overflow: hidden;
  }}
  .bar-stack {{
    display: flex;
    height: 16px;
    min-width: 2px;
    overflow: hidden;
    border-radius: 1px;
    transition: width 0.18s ease;
  }}
  .seg-buy {{ background: #00a86b; height: 100%; }}
  .seg-sell {{ background: #aa2634; height: 100%; }}
  .seg-other {{ background: #8e97a6; height: 100%; }}
  .col-pct {{
    text-align: right;
    color: #e2e8f0;
    font-weight: 500;
  }}

  .foot-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 6px 12px;
    font-size: 11px;
    color: #8b95a5;
    background: #171920;
    border-top: 1px solid #262934;
    gap: 8px;
  }}
  .foot-warn {{ color: #f59e0b; }}
  .foot-ok {{ color: #00c474; }}
  .empty-box {{
    padding: 28px 16px;
    text-align: center;
    color: #94a3b8;
    font-size: 12.5px;
    line-height: 1.5;
  }}

  /* Floating tooltip */
  #tooltip {{
    position: fixed;
    display: none;
    pointer-events: none;
    z-index: 9999;
    background: rgba(15, 19, 28, 0.97);
    border: 1px solid #3c4252;
    border-radius: 6px;
    padding: 8px 11px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
    font-size: 12px;
    color: #e6e8ee;
    min-width: 215px;
    font-variant-numeric: tabular-nums;
  }}
  .tt-head {{
    font-weight: 700;
    font-size: 13px;
    padding-bottom: 5px;
    margin-bottom: 5px;
    border-bottom: 1px solid #2b3040;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
  }}
  .tt-poc {{
    font-size: 10px;
    background: rgba(245,194,66,0.2);
    color: #f5c242;
    padding: 1px 5px;
    border-radius: 3px;
  }}
  .tt-line {{
    display: flex;
    justify-content: space-between;
    gap: 12px;
    margin: 2px 0;
  }}
  .tt-buy {{ color: #00c474; }}
  .tt-sell {{ color: #f23645; }}
  .tt-other {{ color: #9aa3b2; }}
  .tt-sep {{
    border-top: 1px dashed #2e3342;
    margin: 4px 0;
  }}
</style>
</head>
<body>
<div class="grid" id="root"></div>
<div id="tooltip"></div>

<script>
const PANELS = {payload_js};
const state = PANELS.map((p) => ({{
  metric: 'vol',         // 'vol' | 'val' | 'ord'
  topN: p.defaultTopN || 10, // 0 = all
  sortBy: 'price',       // 'price' | 'total'
  sortDir: 'desc',       // 'desc' | 'asc'
}}));

function esc(s) {{
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}}

function fmtNum(n, dec = 0) {{
  return Number(n || 0).toLocaleString('en-US', {{
    minimumFractionDigits: dec,
    maximumFractionDigits: dec,
  }});
}}

function fmtCompact(val, metric) {{
  const v = Number(val || 0);
  if (metric === 'val') {{
    if (Math.abs(v) >= 1e9) return fmtNum(v / 1e9, 2) + 'B';
    if (Math.abs(v) >= 1e6) return fmtNum(v / 1e6, 1) + 'M';
    if (Math.abs(v) >= 1e3) return fmtNum(v / 1e3, 1) + 'K';
    return fmtNum(v, 0);
  }}
  if (metric === 'ord') {{
    return fmtNum(v, 0);
  }}
  // Volume: match screenshot style (e.g. 5,528.5K, 247.1K, 975.8K)
  if (Math.abs(v) >= 1000) return fmtNum(v / 1000, 1) + 'K';
  return fmtNum(v, 0);
}}

function fmtVndShort(v) {{
  const n = Number(v || 0);
  if (Math.abs(n) >= 1e9) return fmtNum(n / 1e9, 2) + ' tỷ';
  if (Math.abs(n) >= 1e6) return fmtNum(n / 1e6, 1) + ' tr';
  return fmtNum(n, 0) + ' đ';
}}

function metricHeaderLabel(metric) {{
  if (metric === 'val') return 'GT';
  if (metric === 'ord') return 'Lệnh';
  return 'KL';
}}

function hideTooltip() {{
  document.getElementById('tooltip').style.display = 'none';
}}

function showTooltip(e, panel, row) {{
  const tt = document.getElementById('tooltip');
  const totVol = panel.totals.vol.total || 0;
  const totVal = panel.totals.val.total || 0;
  const pctVol = totVol > 0 ? (row.vol.total / totVol * 100) : 0;
  const pctVal = totVal > 0 ? (row.val.total / totVal * 100) : 0;
  const rTot = row.vol.total || 1;
  const bShare = row.vol.buy / rTot * 100;
  const sShare = row.vol.sell / rTot * 100;
  const oShare = row.vol.other / rTot * 100;

  let refStr = '';
  if (panel.refPrice && panel.refPrice > 0) {{
    const chg = (row.price - panel.refPrice) / panel.refPrice * 100;
    refStr = ` <span style="font-size:11px;color:${{row.color}}">(${{chg >= 0 ? '+' : ''}}${{chg.toFixed(2)}}%)</span>`;
  }}

  const pocTag = row.isPoc ? `<span class="tt-poc">POC</span>` : '';
  const ordLines = panel.orderSplitAvailable
    ? `<div class="tt-sep"></div>
       <div class="tt-line"><span>Số lệnh M / B</span><span><b class="tt-buy">${{fmtNum(row.ord.buy)}}</b> / <b class="tt-sell">${{fmtNum(row.ord.sell)}}</b></span></div>`
    : (row.ord.total > 0
      ? `<div class="tt-sep"></div><div class="tt-line"><span>Tổng số lệnh</span><span><b>${{fmtNum(row.ord.total)}}</b></span></div>`
      : '');

  tt.innerHTML = `
    <div class="tt-head">
      <span>Giá <span style="color:${{row.color}}">${{row.price.toFixed(2)}}</span>${{refStr}}</span>
      ${{pocTag}}
    </div>
    <div class="tt-line"><span class="tt-buy">■ Mua</span><span>${{fmtNum(row.vol.buy)}} (${{bShare.toFixed(1)}}%)</span></div>
    <div class="tt-line"><span class="tt-sell">■ Bán</span><span>${{fmtNum(row.vol.sell)}} (${{sShare.toFixed(1)}}%)</span></div>
    ${{row.vol.other > 0 ? `<div class="tt-line"><span class="tt-other">■ CXĐ</span><span>${{fmtNum(row.vol.other)}} (${{oShare.toFixed(1)}}%)</span></div>` : ''}}
    <div class="tt-sep"></div>
    <div class="tt-line"><span>Tổng KL</span><span><b>${{fmtNum(row.vol.total)}}</b> (${{pctVol.toFixed(2)}}%)</span></div>
    <div class="tt-line"><span>Tổng GT</span><span><b>${{fmtVndShort(row.val.total)}}</b> (${{pctVal.toFixed(2)}}%)</span></div>
    ${{ordLines}}
  `;
  tt.style.display = 'block';
  moveTooltip(e);
}}

function moveTooltip(e) {{
  const tt = document.getElementById('tooltip');
  if (tt.style.display !== 'block') return;
  const pad = 14;
  let x = e.clientX + pad;
  let y = e.clientY + pad;
  const tw = tt.offsetWidth || 220;
  const th = tt.offsetHeight || 150;
  if (x + tw > window.innerWidth - 6) x = e.clientX - tw - pad;
  if (y + th > window.innerHeight - 6) y = Math.max(6, e.clientY - th - pad);
  tt.style.left = x + 'px';
  tt.style.top = y + 'px';
}}

function renderCard(idx) {{
  const p = PANELS[idx];
  const st = state[idx];
  const card = document.getElementById(`card-${{idx}}`);
  if (!card) return;

  const m = st.metric;
  const totObj = p.totals[m] || {{ total: 0, buy: 0, sell: 0, other: 0 }};
  const mLbl = metricHeaderLabel(m);

  // Filter Top N by current metric's total (matching FireAnt behavior)
  let rows = (p.rows || []).slice();
  if (st.topN > 0 && rows.length > st.topN) {{
    rows.sort((a, b) => (b[m].total || 0) - (a[m].total || 0));
    rows = rows.slice(0, st.topN);
  }}

  // Sort displayed rows
  rows.sort((a, b) => {{
    const va = st.sortBy === 'price' ? a.price : (a[m].total || 0);
    const vb = st.sortBy === 'price' ? b.price : (b[m].total || 0);
    return st.sortDir === 'desc' ? (vb - va) : (va - vb);
  }});

  const maxRowTotal = rows.reduce((mx, r) => Math.max(mx, r[m].total || 0), 0) || 1;
  const grandTotal = totObj.total || 0;

  const priceUpCls = (st.sortBy === 'price' && st.sortDir === 'asc') ? 'arr active' : 'arr';
  const priceDnCls = (st.sortBy === 'price' && st.sortDir === 'desc') ? 'arr active' : 'arr';
  const totUpCls = (st.sortBy === 'total' && st.sortDir === 'asc') ? 'arr active' : 'arr';
  const totDnCls = (st.sortBy === 'total' && st.sortDir === 'desc') ? 'arr active' : 'arr';

  const hasOther = (totObj.other || 0) > 0;
  const otherSummary = hasOther
    ? `<span class="sum-item"><span class="sum-val-other">CXĐ: ${{fmtCompact(totObj.other, m)}}</span></span>`
    : '';

  const showOrdDisabled = (m === 'ord' && !p.orderSplitAvailable);
  let bodyHtml = '';
  if (!p.rows || p.rows.length === 0) {{
    bodyHtml = `<div class="empty-box">${{esc(p.warningNote || 'Chưa có dữ liệu khớp lệnh cho kỳ này.')}}</div>`;
  }} else {{
    const rowsHtml = rows.map((r, ri) => {{
      const rv = r[m] || {{ total: 0, buy: 0, sell: 0, other: 0 }};
      const rowPct = grandTotal > 0 ? (rv.total / grandTotal * 100) : 0;
      const barWidthPct = Math.max((rv.total / maxRowTotal) * 96, 1.5);
      const bPct = rv.total > 0 ? (rv.buy / rv.total * 100) : 0;
      const sPct = rv.total > 0 ? (rv.sell / rv.total * 100) : 0;
      const oPct = rv.total > 0 ? Math.max(0, 100 - bPct - sPct) : 0;
      const pocCls = r.isPoc ? 'data-row poc-row' : 'data-row';
      const pocDot = r.isPoc ? '<span class="poc-dot" title="POC"></span>' : '';
      return `<div class="${{pocCls}}" data-panel="${{idx}}" data-row-idx="${{ri}}">
        <div class="col-price" style="color:${{r.color}}">${{r.price.toFixed(2)}}${{pocDot}}</div>
        <div class="col-total">${{fmtCompact(rv.total, m)}}</div>
        <div class="col-bar">
          <div class="bar-stack" style="width:${{barWidthPct.toFixed(2)}}%">
            ${{bPct > 0 ? `<div class="seg-buy" style="width:${{bPct.toFixed(2)}}%"></div>` : ''}}
            ${{sPct > 0 ? `<div class="seg-sell" style="width:${{sPct.toFixed(2)}}%"></div>` : ''}}
            ${{oPct > 0.05 ? `<div class="seg-other" style="width:${{oPct.toFixed(2)}}%"></div>` : ''}}
          </div>
        </div>
        <div class="col-pct">${{rowPct.toFixed(2)}}</div>
      </div>`;
    }}).join('');
    bodyHtml = `<div class="rows-wrap">${{rowsHtml}}</div>`;
  }}

  const warnBadge = p.warningNote && p.rows.length > 0
    ? `<span class="foot-warn">⚠ ${{esc(p.warningNote)}}</span>`
    : (p.sourceNote ? `<span class="foot-ok">● ${{esc(p.sourceNote)}}</span>` : '<span></span>');
  const refBadge = p.refPrice > 0 ? `<span>TC: ${{p.refPrice.toFixed(2)}}</span>` : '';
  const ordNote = showOrdDisabled ? ' <span class="foot-warn">(chưa tách M/B)</span>' : '';

  card.innerHTML = `
    <div class="card-title-row">
      <div class="card-title-left">
        <span class="sym-badge">${{esc(p.symbol)}}</span>
        <span class="period-pill">${{esc(p.periodLabel)}}</span>
        ${{p.dateLabel ? `<span class="date-lbl" title="${{esc(p.dateLabel)}}">${{esc(p.dateLabel)}}</span>` : ''}}
      </div>
      <div class="metric-toggle">
        <button data-act="metric" data-val="vol" class="${{m === 'vol' ? 'active' : ''}}" title="Khối lượng">KL</button>
        <button data-act="metric" data-val="val" class="${{m === 'val' ? 'active' : ''}}" title="Giá trị (VNĐ)">GT</button>
        <button data-act="metric" data-val="ord" class="${{m === 'ord' ? 'active' : ''}}" title="Số lượng lệnh">Lệnh</button>
      </div>
    </div>
    <div class="summary-row">
      <span class="sum-item"><span class="sum-lbl">${{mLbl}}:</span> <span class="sum-val-tot">${{fmtCompact(totObj.total, m)}}</span></span>
      <span class="sum-item"><span class="sum-lbl">M:</span> <span class="sum-val-buy">${{fmtCompact(totObj.buy, m)}}</span></span>
      <span class="sum-item"><span class="sum-lbl">B:</span> <span class="sum-val-sell">${{fmtCompact(totObj.sell, m)}}</span></span>
      ${{otherSummary}}
    </div>
    <div class="legend-row">
      <div class="legend-items">
        <span class="lg-item"><span class="sq sq-buy"></span>Mua</span>
        <span class="lg-item"><span class="sq sq-sell"></span>Bán</span>
        <span class="lg-item"><span class="sq sq-other"></span>Không xác định</span>
      </div>
      <select class="topn-select" data-act="topn" title="Số mức giá hiển thị (ưu tiên KL cao nhất)">
        <option value="10" ${{st.topN === 10 ? 'selected' : ''}}>10</option>
        <option value="15" ${{st.topN === 15 ? 'selected' : ''}}>15</option>
        <option value="20" ${{st.topN === 20 ? 'selected' : ''}}>20</option>
        <option value="30" ${{st.topN === 30 ? 'selected' : ''}}>30</option>
        <option value="0" ${{st.topN === 0 ? 'selected' : ''}}>Tất cả</option>
      </select>
    </div>
    <div class="tbl-head">
      <button class="sort-btn" data-act="sort" data-val="price">
        Giá <span class="sort-arrows"><span class="${{priceUpCls}}">▲</span><span class="${{priceDnCls}}">▼</span></span>
      </button>
      <button class="sort-btn" data-act="sort" data-val="total">
        Tổng <span class="sort-arrows"><span class="${{totUpCls}}">▲</span><span class="${{totDnCls}}">▼</span></span>
      </button>
      <div></div>
      <div class="hdr-pct">%</div>
    </div>
    ${{bodyHtml}}
    <div class="foot-row">
      <div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${{warnBadge}}${{ordNote}}</div>
      <div style="white-space:nowrap;">${{refBadge}}</div>
    </div>
  `;

  // Bind metric buttons
  card.querySelectorAll('button[data-act="metric"]').forEach((btn) => {{
    btn.addEventListener('click', () => {{
      st.metric = btn.dataset.val;
      renderCard(idx);
    }});
  }});

  // Bind sort buttons
  card.querySelectorAll('button[data-act="sort"]').forEach((btn) => {{
    btn.addEventListener('click', () => {{
      const col = btn.dataset.val;
      if (st.sortBy === col) {{
        st.sortDir = st.sortDir === 'desc' ? 'asc' : 'desc';
      }} else {{
        st.sortBy = col;
        st.sortDir = 'desc';
      }}
      renderCard(idx);
    }});
  }});

  // Bind Top-N select
  const sel = card.querySelector('select[data-act="topn"]');
  if (sel) {{
    sel.addEventListener('change', () => {{
      st.topN = parseInt(sel.value, 10);
      renderCard(idx);
    }});
  }}

  // Bind row hover tooltips
  card.querySelectorAll('.data-row').forEach((el) => {{
    const ri = parseInt(el.dataset.rowIdx, 10);
    const rowObj = rows[ri];
    el.addEventListener('mouseenter', (ev) => showTooltip(ev, p, rowObj));
    el.addEventListener('mousemove', moveTooltip);
    el.addEventListener('mouseleave', hideTooltip);
  }});
}}

function init() {{
  const root = document.getElementById('root');
  root.innerHTML = PANELS.map((_, idx) => `<div class="card" id="card-${{idx}}"></div>`).join('');
  PANELS.forEach((_, idx) => renderCard(idx));
}}

init();
</script>
</body>
</html>
"""
    components.html(doc, height=height, scrolling=False)


def render_money_flow_profile_html(
    datasets: List[dict],
    active_key: str = "day",
    default_top_n: int = 10,
    title: str = "BIỂU ĐỒ DÒNG TIỀN & KHỐI LƯỢNG THEO MỨC GIÁ",
    height: Optional[int] = None,
) -> None:
    """
    Renders the modern dark-terminal Money Flow & Volume Profile chart with:
      - Uppercase title & ticker/volume/value summary line
      - Glowing pill timeframe switcher: Khung Ngày (D) | Khung Tuần (W) | Khung Tháng (M)
      - 4-column KPI summary bar (Tổng giá trị | Mua chủ động | Bán chủ động | POC)
      - Horizontal stacked bar chart (Mua green | Bán red | Không xác định gray)
      - Inline bar text ('Mua: X tỷ | Bán: Y tỷ') + right-side dual label ('Z tỷ' / '(W CP)')
      - Shaded Value Area band with 'VÙNG GIÁ TRỊ TRỌNG YẾU (VALUE AREA)' label
      - Glowing amber border & pill badge for POC ('★ POC (VÙNG GIÁ TRỊ LỚN NHẤT: ...)')
      - Nice round X-axis grid & interactive hover tooltips + Top-N/Sort/Unit controls
    """
    if not datasets:
        return

    keys = [d["key"] for d in datasets]
    if active_key not in keys:
        active_key = keys[0]

    if height is None:
        max_rows = 0
        for d in datasets:
            r_len = len(d.get("data", {}).get("rows", []))
            shown = min(r_len, default_top_n) if default_top_n > 0 else min(r_len, 18)
            max_rows = max(max_rows, shown)
        max_rows = max(max_rows, 8)
        height = 330 + max_rows * 44

    payload_js = _json_for_script(datasets)
    title_js = _json_for_script(title)
    active_js = _json_for_script(active_key)

    doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    color: #e6edf3;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Arial, sans-serif;
    font-size: 13px;
    line-height: 1.35;
    overflow-x: hidden;
  }}

  .shell {{
    background:
      radial-gradient(ellipse 70% 45% at 50% 0%, rgba(18, 52, 86, 0.28), transparent 65%),
      linear-gradient(180deg, #0b1019 0%, #090d14 100%);
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 20px 22px 16px 22px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);
  }}

  /* Header */
  .hdr-top {{
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }}
  .hdr-title {{
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 0.4px;
    color: #f8fafc;
    text-transform: uppercase;
  }}
  .hdr-sub {{
    margin-top: 4px;
    font-size: 13px;
    color: #94a3b8;
    font-variant-numeric: tabular-nums;
  }}
  .hdr-sub b {{ color: #e2e8f0; font-weight: 600; }}
  .hdr-tools {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .mini-ctrl {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: #111827;
    border: 1px solid #263246;
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 12px;
    color: #cbd5e1;
  }}
  .mini-ctrl select {{
    background: transparent;
    color: #f1f5f9;
    border: none;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    outline: none;
  }}
  .mini-ctrl select option {{
    background: #0f172a;
    color: #f1f5f9;
  }}
  .mini-btn {{
    background: #111827;
    color: #cbd5e1;
    border: 1px solid #263246;
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.14s ease;
  }}
  .mini-btn:hover {{
    border-color: #38bdf8;
    color: #f8fafc;
  }}
  .mini-btn.active {{
    background: rgba(56, 189, 248, 0.16);
    border-color: #38bdf8;
    color: #38bdf8;
  }}

  /* Timeframe pill bar */
  .tf-row {{
    margin-top: 14px;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }}
  .tf-lbl {{
    font-size: 12px;
    font-weight: 600;
    color: #94a3b8;
    letter-spacing: 0.4px;
    text-transform: uppercase;
  }}
  .tf-pill {{
    background: rgba(15, 23, 42, 0.85);
    color: #cbd5e1;
    border: 1px solid #334155;
    border-radius: 9px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.18s ease;
  }}
  .tf-pill:hover {{
    border-color: #60a5fa;
    color: #f8fafc;
  }}
  .tf-pill.active {{
    background: linear-gradient(180deg, rgba(14, 116, 144, 0.42) 0%, rgba(12, 74, 110, 0.55) 100%);
    border-color: #38bdf8;
    color: #f0f9ff;
    box-shadow: 0 0 14px rgba(56, 189, 248, 0.36), inset 0 0 8px rgba(56, 189, 248, 0.16);
  }}
  .tf-warn {{
    margin-left: auto;
    font-size: 11.5px;
    color: #fbbf24;
    background: rgba(245, 158, 11, 0.1);
    border: 1px solid rgba(245, 158, 11, 0.3);
    border-radius: 6px;
    padding: 3px 9px;
  }}
  .tf-ok {{
    margin-left: auto;
    font-size: 11.5px;
    color: #34d399;
    background: rgba(16, 185, 129, 0.1);
    border: 1px solid rgba(16, 185, 129, 0.28);
    border-radius: 6px;
    padding: 3px 9px;
  }}

  /* 4-column KPI strip */
  .kpi-box {{
    margin-top: 14px;
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    background: rgba(17, 24, 39, 0.72);
    border: 1px solid #263246;
    border-radius: 10px;
    padding: 13px 18px;
    gap: 12px;
  }}
  @media (max-width: 820px) {{
    .kpi-box {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .kpi-item {{
    padding-left: 14px;
    border-left: 1px solid rgba(148, 163, 184, 0.14);
    font-variant-numeric: tabular-nums;
  }}
  .kpi-item:first-child {{ padding-left: 0; border-left: none; }}
  .kpi-lbl {{
    font-size: 12.5px;
    color: #94a3b8;
    margin-bottom: 3px;
  }}
  .kpi-val {{
    font-size: 17px;
    font-weight: 700;
    color: #f8fafc;
    display: flex;
    align-items: baseline;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .kpi-val.buy {{ color: #2dd488; }}
  .kpi-val.sell {{ color: #f2555a; }}
  .kpi-val.poc {{ color: #f5c242; }}
  .kpi-sub {{
    font-size: 13.5px;
    font-weight: 500;
    opacity: 0.9;
  }}
  .kpi-sub.muted {{ color: #cbd5e1; }}

  /* Chart area */
  .chart-wrap {{
    margin-top: 18px;
    position: relative;
  }}
  .rows-scroll {{
    max-height: 540px;
    overflow-y: auto;
    overflow-x: hidden;
    padding-right: 2px;
    scrollbar-width: thin;
    scrollbar-color: #334155 #0b1019;
  }}
  .rows-scroll::-webkit-scrollbar {{ width: 5px; }}
  .rows-scroll::-webkit-scrollbar-track {{ background: #0b1019; }}
  .rows-scroll::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 3px; }}

  .plot-row {{
    display: grid;
    grid-template-columns: 62px minmax(0, 1fr);
    align-items: center;
    gap: 10px;
    position: relative;
    padding: 5px 0;
  }}
  .plot-row.poc-spacer {{
    padding-top: 28px;
    padding-bottom: 8px;
  }}
  .price-lbl {{
    text-align: right;
    font-size: 13px;
    font-weight: 600;
    color: #d1d5db;
    font-variant-numeric: tabular-nums;
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 5px;
  }}
  .price-dot {{
    width: 6px;
    height: 6px;
    border-radius: 50%;
    flex-shrink: 0;
  }}

  .track {{
    position: relative;
    height: 30px;
    display: flex;
    align-items: center;
  }}
  .grid-line {{
    position: absolute;
    top: -6px;
    bottom: -6px;
    width: 1px;
    background: rgba(148, 163, 184, 0.12);
    pointer-events: none;
    z-index: 0;
  }}
  .va-bg {{
    position: absolute;
    left: 0;
    right: 0;
    top: -5px;
    bottom: -5px;
    background: linear-gradient(90deg, rgba(245, 194, 66, 0.08) 0%, rgba(245, 194, 66, 0.13) 100%);
    pointer-events: none;
    z-index: 0;
  }}
  .va-label {{
    position: absolute;
    right: 12px;
    top: 50%;
    transform: translateY(-50%);
    text-align: right;
    font-size: 11px;
    font-weight: 700;
    color: #f5d073;
    letter-spacing: 0.35px;
    line-height: 1.2;
    text-shadow: 0 1px 4px rgba(0,0,0,0.65);
    pointer-events: none;
    z-index: 2;
  }}

  .bar-group {{
    position: relative;
    z-index: 2;
    display: flex;
    align-items: center;
    height: 28px;
    width: 100%;
  }}
  .bar-shell {{
    position: relative;
    display: flex;
    height: 28px;
    border-radius: 0 4px 4px 0;
    overflow: hidden;
    min-width: 3px;
    transition: width 0.24s ease, filter 0.12s ease;
    cursor: pointer;
  }}
  .plot-row:hover .bar-shell {{
    filter: brightness(1.1);
  }}
  .bar-shell.is-poc {{
    border: 1.5px solid #f5c242;
    border-radius: 3px;
    box-shadow: 0 0 16px rgba(245, 194, 66, 0.55), 0 0 6px rgba(245, 194, 66, 0.4);
  }}
  .seg-buy {{
    background: linear-gradient(90deg, #0ea86d 0%, #16c17e 100%);
    height: 100%;
  }}
  .seg-sell {{
    background: linear-gradient(90deg, #dc3a46 0%, #ef4b53 100%);
    height: 100%;
  }}
  .seg-other {{
    background: #64748b;
    height: 100%;
  }}
  .bar-inner-txt {{
    position: absolute;
    left: 0;
    right: 0;
    top: 0;
    bottom: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0 10px;
    font-size: 12px;
    font-weight: 600;
    color: #ffffff;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    text-shadow: 0 1px 3px rgba(0, 0, 0, 0.55);
    pointer-events: none;
    font-variant-numeric: tabular-nums;
  }}

  .bar-right-lbl {{
    margin-left: 10px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    line-height: 1.15;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
    z-index: 3;
  }}
  .lbl-main {{
    font-size: 13.5px;
    font-weight: 700;
    color: #f8fafc;
  }}
  .lbl-sub {{
    font-size: 11px;
    color: #94a3b8;
    font-weight: 500;
  }}

  .poc-badge {{
    position: absolute;
    right: 6px;
    top: -28px;
    z-index: 5;
    background: linear-gradient(180deg, rgba(120, 88, 22, 0.85) 0%, rgba(78, 56, 12, 0.92) 100%);
    border: 1px solid #f5c242;
    color: #fde68a;
    border-radius: 5px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.25px;
    white-space: nowrap;
    box-shadow: 0 0 10px rgba(245, 194, 66, 0.35);
    pointer-events: none;
  }}

  /* X Axis */
  .xaxis-row {{
    display: grid;
    grid-template-columns: 62px minmax(0, 1fr);
    gap: 10px;
    margin-top: 8px;
    font-variant-numeric: tabular-nums;
  }}
  .xaxis-ticks {{
    position: relative;
    height: 20px;
    border-top: 1px solid rgba(148, 163, 184, 0.22);
  }}
  .tick-lbl {{
    position: absolute;
    top: 4px;
    transform: translateX(-50%);
    font-size: 11.5px;
    color: #94a3b8;
    white-space: nowrap;
  }}
  .tick-lbl.first {{ transform: translateX(0); }}
  .tick-lbl.last {{ transform: translateX(-100%); }}
  .xaxis-title {{
    text-align: center;
    font-size: 12px;
    color: #94a3b8;
    margin-top: 4px;
    font-weight: 500;
  }}

  .legend-foot {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 11.5px;
    color: #94a3b8;
  }}
  .lg-group {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }}
  .lg-it {{ display: inline-flex; align-items: center; gap: 5px; }}
  .dot-buy {{ width: 10px; height: 10px; border-radius: 2px; background: #12b877; display: inline-block; }}
  .dot-sell {{ width: 10px; height: 10px; border-radius: 2px; background: #e5424b; display: inline-block; }}
  .dot-other {{ width: 10px; height: 10px; border-radius: 2px; background: #64748b; display: inline-block; }}
  .dot-va {{ width: 10px; height: 10px; border-radius: 2px; background: rgba(245, 194, 66, 0.35); border: 1px solid rgba(245,194,66,0.6); display: inline-block; }}

  .empty-state {{
    padding: 46px 20px;
    text-align: center;
    color: #94a3b8;
    font-size: 13.5px;
    line-height: 1.6;
    background: rgba(17, 24, 39, 0.45);
    border: 1px dashed #334155;
    border-radius: 10px;
    margin-top: 14px;
  }}

  /* Floating tooltip */
  #tt {{
    position: fixed;
    display: none;
    pointer-events: none;
    z-index: 9999;
    background: rgba(11, 16, 25, 0.97);
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 10px 13px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
    font-size: 12px;
    color: #e6edf3;
    min-width: 245px;
    font-variant-numeric: tabular-nums;
  }}
  .tt-h {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-weight: 700;
    font-size: 13px;
    padding-bottom: 6px;
    margin-bottom: 6px;
    border-bottom: 1px solid #1e293b;
  }}
  .tt-tag {{
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 4px;
    font-weight: 700;
  }}
  .tt-tag.poc {{ background: rgba(245,194,66,0.2); color: #fde68a; border: 1px solid rgba(245,194,66,0.5); }}
  .tt-tag.va {{ background: rgba(245,194,66,0.1); color: #f5d073; }}
  .tt-r {{ display: flex; justify-content: space-between; gap: 12px; margin: 2.5px 0; }}
  .tt-b {{ color: #2dd488; }}
  .tt-s {{ color: #f2555a; }}
  .tt-o {{ color: #94a3b8; }}
  .tt-div {{ border-top: 1px dashed #263246; margin: 5px 0; }}
</style>
</head>
<body>
<div class="shell" id="app"></div>
<div id="tt"></div>

<script>
const DATASETS = {payload_js};
const CHART_TITLE = {title_js};
let st = {{
  activeKey: {active_js},
  topN: {int(default_top_n)},
  sortBy: 'price', // 'price' | 'total'
  sortDir: 'desc',
  unit: 'auto',    // 'auto' | 'bn' | 'tr'
}};

function esc(s) {{
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}}

function fmtNum(n, dec = 0) {{
  return Number(n || 0).toLocaleString('en-US', {{
    minimumFractionDigits: dec,
    maximumFractionDigits: dec,
  }});
}}

function fmtVolK(v) {{
  const n = Number(v || 0);
  if (Math.abs(n) >= 1000) return fmtNum(n / 1000, 1) + 'K';
  return fmtNum(n, 0);
}}

function chooseUnit(rows) {{
  if (st.unit === 'bn') return {{ div: 1e9, suffix: 'tỷ', axisName: 'VNĐ (Tổng giá trị)', fullSuffix: 'tỷ VNĐ', dec: 2 }};
  if (st.unit === 'tr') return {{ div: 1e6, suffix: 'tr', axisName: 'Triệu VNĐ (Tổng giá trị)', fullSuffix: 'triệu VNĐ', dec: 1 }};
  const mx = (rows || []).reduce((m, r) => Math.max(m, r.val.total || 0), 0);
  if (mx > 0 && mx < 1.2e9) {{
    return {{ div: 1e6, suffix: 'tr', axisName: 'Triệu VNĐ (Tổng giá trị)', fullSuffix: 'triệu VNĐ', dec: 1 }};
  }}
  return {{ div: 1e9, suffix: 'tỷ', axisName: 'VNĐ (Tổng giá trị)', fullSuffix: 'tỷ VNĐ', dec: 2 }};
}}

function niceTicks(maxVal, targetCount = 6) {{
  if (maxVal <= 0) return {{ axisMax: 10, ticks: [0, 2, 4, 6, 8, 10] }};
  const rawStep = maxVal / targetCount;
  const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const frac = rawStep / pow;
  let niceFrac = 1;
  if (frac <= 1) niceFrac = 1;
  else if (frac <= 2) niceFrac = 2;
  else if (frac <= 2.5) niceFrac = 2.5;
  else if (frac <= 5) niceFrac = 5;
  else niceFrac = 10;
  const step = niceFrac * pow;
  const axisMax = Math.ceil(maxVal / step) * step;
  const ticks = [];
  for (let v = 0; v <= axisMax + step * 1e-6; v += step) {{
    ticks.push(Math.round(v * 1000) / 1000);
  }}
  return {{ axisMax, ticks }};
}}

function showTT(e, p, r, u) {{
  const tt = document.getElementById('tt');
  const totV = p.totals.val.total || 0;
  const rowTot = r.val.total || 1;
  const bPct = r.val.buy / rowTot * 100;
  const sPct = r.val.sell / rowTot * 100;
  const oPct = r.val.other / rowTot * 100;
  const shareAll = totV > 0 ? (r.val.total / totV * 100) : 0;

  let refHtml = '';
  if (p.refPrice && p.refPrice > 0) {{
    const chg = (r.price - p.refPrice) / p.refPrice * 100;
    refHtml = ` <span style="font-size:11px;color:${{r.color}}">(${{chg >= 0 ? '+' : ''}}${{chg.toFixed(2)}}%)</span>`;
  }}

  const tagHtml = r.isPoc
    ? '<span class="tt-tag poc">★ POC</span>'
    : (r.inValueArea ? '<span class="tt-tag va">Value Area</span>' : '');

  const ordHtml = p.orderSplitAvailable
    ? `<div class="tt-div"></div>
       <div class="tt-r"><span>Số lệnh M / B</span><span><b class="tt-b">${{fmtNum(r.ord.buy)}}</b> / <b class="tt-s">${{fmtNum(r.ord.sell)}}</b></span></div>`
    : (r.ord.total > 0
      ? `<div class="tt-div"></div><div class="tt-r"><span>Tổng số lệnh</span><span><b>${{fmtNum(r.ord.total)}}</b></span></div>`
      : '');

  tt.innerHTML = `
    <div class="tt-h">
      <span>Giá <span style="color:${{r.color}}">${{r.price.toFixed(2)}}</span>${{refHtml}}</span>
      ${{tagHtml}}
    </div>
    <div class="tt-r"><span class="tt-b">■ Mua chủ động</span><span>${{fmtNum(r.val.buy / u.div, u.dec)}} ${{u.suffix}} (${{bPct.toFixed(1)}}%)</span></div>
    <div class="tt-r"><span class="tt-s">■ Bán chủ động</span><span>${{fmtNum(r.val.sell / u.div, u.dec)}} ${{u.suffix}} (${{sPct.toFixed(1)}}%)</span></div>
    ${{r.val.other > 0 ? `<div class="tt-r"><span class="tt-o">■ CXĐ</span><span>${{fmtNum(r.val.other / u.div, u.dec)}} ${{u.suffix}} (${{oPct.toFixed(1)}}%)</span></div>` : ''}}
    <div class="tt-div"></div>
    <div class="tt-r"><span>Tổng giá trị</span><span><b>${{fmtNum(r.val.total / u.div, u.dec)}} ${{u.suffix}}</b> (${{shareAll.toFixed(2)}}%)</span></div>
    <div class="tt-r"><span>Tổng khối lượng</span><span><b>${{fmtNum(r.vol.total)}} CP</b></span></div>
    ${{ordHtml}}
  `;
  tt.style.display = 'block';
  moveTT(e);
}}

function moveTT(e) {{
  const tt = document.getElementById('tt');
  if (tt.style.display !== 'block') return;
  const pad = 14;
  let x = e.clientX + pad;
  let y = e.clientY + pad;
  const tw = tt.offsetWidth || 250;
  const th = tt.offsetHeight || 160;
  if (x + tw > window.innerWidth - 6) x = e.clientX - tw - pad;
  if (y + th > window.innerHeight - 6) y = Math.max(6, e.clientY - th - pad);
  tt.style.left = x + 'px';
  tt.style.top = y + 'px';
}}

function hideTT() {{
  document.getElementById('tt').style.display = 'none';
}}

function render() {{
  const ds = DATASETS.find((d) => d.key === st.activeKey) || DATASETS[0];
  const p = ds.data;
  const allRows = (p.rows || []).slice();
  const u = chooseUnit(allRows);

  // Totals (always over the entire period)
  const totVal = p.totals.val.total || 0;
  const buyVal = p.totals.val.buy || 0;
  const sellVal = p.totals.val.sell || 0;
  const otherVal = p.totals.val.other || 0;
  const totVol = p.totals.vol.total || 0;

  const buyPct = totVal > 0 ? (buyVal / totVal * 100) : 0;
  const sellPct = totVal > 0 ? (sellVal / totVal * 100) : 0;
  const otherPct = totVal > 0 ? (otherVal / totVal * 100) : 0;

  // Pick POC across entire period
  let pocRow = null;
  for (const r of allRows) {{
    if (r.isPoc) {{ pocRow = r; break; }}
  }}
  if (!pocRow && allRows.length > 0) {{
    pocRow = allRows.reduce((best, r) => (r.val.total > best.val.total ? r : best), allRows[0]);
  }}

  // Filter Top N rows by total value (always keep POC visible)
  let rows = allRows.slice();
  if (st.topN > 0 && rows.length > st.topN) {{
    rows.sort((a, b) => (b.val.total || 0) - (a.val.total || 0));
    rows = rows.slice(0, st.topN);
    if (pocRow && !rows.some((r) => Math.abs(r.price - pocRow.price) < 1e-4)) {{
      rows[rows.length - 1] = pocRow;
    }}
  }}

  // Sort display rows
  rows.sort((a, b) => {{
    const va = st.sortBy === 'price' ? a.price : (a.val.total || 0);
    const vb = st.sortBy === 'price' ? b.price : (b.val.total || 0);
    return st.sortDir === 'desc' ? (vb - va) : (va - vb);
  }});

  // Timeframe pill buttons
  const pillsHtml = DATASETS.map((d) => {{
    const isAct = d.key === st.activeKey;
    const lbl = isAct ? `${{esc(d.label)}} - Đang xem` : esc(d.label);
    return `<button class="tf-pill ${{isAct ? 'active' : ''}}" data-act="tf" data-val="${{esc(d.key)}}">${{lbl}}</button>`;
  }}).join('');

  const noteBadge = p.warningNote && rows.length > 0
    ? `<span class="tf-warn">⚠ ${{esc(p.warningNote)}}</span>`
    : (p.sourceNote && rows.length > 0
      ? `<span class="tf-ok">● ${{esc(p.sourceNote)}}${{p.dateLabel ? ' • ' + esc(p.dateLabel) : ''}}</span>`
      : '');

  const kpiPocMain = pocRow ? `${{pocRow.price.toFixed(2)}} VNĐ` : '—';
  const kpiPocSub = pocRow ? `(${{fmtNum(pocRow.val.total / u.div, u.dec)}} ${{u.suffix}})` : '';

  // Chart body
  let chartHtml = '';
  if (rows.length === 0) {{
    chartHtml = `<div class="empty-state">${{esc(p.warningNote || 'Chưa có dữ liệu khớp lệnh cho khung thời gian này.')}}<br><span style="font-size:12px;color:#64748b;">Gợi ý: Lưu dữ liệu Live vào MySQL mỗi phiên để cộng dồn đầy đủ Khung Tuần (W) và Khung Tháng (M).</span></div>`;
  }} else {{
    const maxBarValU = rows.reduce((mx, r) => Math.max(mx, (r.val.total || 0) / u.div), 0);
    // Reserve ~12% right space so dual labels never clip & produce crisp ticks (0, 5, 10, 15, 20, 25, 30)
    const {{ axisMax, ticks }} = niceTicks(maxBarValU * 1.12, 6);

    // Choose one non-POC Value Area row to place the VA label cleanly
    const vaIndices = [];
    rows.forEach((r, i) => {{ if (r.inValueArea && !r.isPoc) vaIndices.push(i); }});
    const vaLabelIdx = vaIndices.length > 0 ? vaIndices[0] : -1;

    const gridHtml = ticks.map((t) => {{
      const pct = (t / axisMax) * 100;
      return `<div class="grid-line" style="left:${{pct.toFixed(3)}}%"></div>`;
    }}).join('');

    const rowsHtml = rows.map((r, ri) => {{
      const rowU = (r.val.total || 0) / u.div;
      const buyU = (r.val.buy || 0) / u.div;
      const sellU = (r.val.sell || 0) / u.div;
      const barPct = Math.min((rowU / axisMax) * 100, 96);

      const bSeg = r.val.total > 0 ? (r.val.buy / r.val.total * 100) : 0;
      const sSeg = r.val.total > 0 ? (r.val.sell / r.val.total * 100) : 0;
      const oSeg = r.val.total > 0 ? Math.max(0, 100 - bSeg - sSeg) : 0;

      const innerTxt = barPct >= 18
        ? `Mua: ${{fmtNum(buyU, u.dec)}} ${{u.suffix}} | Bán: ${{fmtNum(sellU, u.dec)}} ${{u.suffix}}`
        : '';

      const vaBg = r.inValueArea ? '<div class="va-bg"></div>' : '';
      const vaLbl = ri === vaLabelIdx
        ? '<div class="va-label">VÙNG GIÁ TRỊ TRỌNG YẾU<br>(VALUE AREA)</div>'
        : '';

      const pocBadge = r.isPoc
        ? `<div class="poc-badge">★ POC (VÙNG GIÁ TRỊ LỚN NHẤT: ${{fmtNum(rowU, u.dec)}} ${{u.fullSuffix}})</div>`
        : '';

      return `<div class="plot-row ${{r.isPoc ? 'poc-spacer' : ''}}" data-ri="${{ri}}">
        <div class="price-lbl">
          <span class="price-dot" style="background:${{r.color}}" title="Màu theo giá tham chiếu"></span>
          <span>${{r.price.toFixed(2)}}</span>
        </div>
        <div class="track">
          ${{vaBg}}
          ${{gridHtml}}
          ${{vaLbl}}
          <div class="bar-group">
            <div class="bar-shell ${{r.isPoc ? 'is-poc' : ''}}" style="width:${{Math.max(barPct, 0.8).toFixed(2)}}%">
              ${{bSeg > 0 ? `<div class="seg-buy" style="width:${{bSeg.toFixed(2)}}%"></div>` : ''}}
              ${{sSeg > 0 ? `<div class="seg-sell" style="width:${{sSeg.toFixed(2)}}%"></div>` : ''}}
              ${{oSeg > 0.05 ? `<div class="seg-other" style="width:${{oSeg.toFixed(2)}}%"></div>` : ''}}
              ${{innerTxt ? `<div class="bar-inner-txt">${{innerTxt}}</div>` : ''}}
            </div>
            <div class="bar-right-lbl">
              <span class="lbl-main">${{fmtNum(rowU, u.dec)}} ${{u.suffix}}</span>
              <span class="lbl-sub">(${{fmtVolK(r.vol.total)}} CP)</span>
            </div>
          </div>
          ${{pocBadge}}
        </div>
      </div>`;
    }}).join('');

    const ticksHtml = ticks.map((t, i) => {{
      const pct = (t / axisMax) * 100;
      const cls = i === 0 ? 'tick-lbl first' : (i === ticks.length - 1 ? 'tick-lbl last' : 'tick-lbl');
      const txt = t === 0 ? '0' : `${{fmtNum(t, Number.isInteger(t) ? 0 : 1)}} ${{u.suffix}}`;
      return `<span class="${{cls}}" style="left:${{pct.toFixed(3)}}%">${{txt}}</span>`;
    }}).join('');

    chartHtml = `
      <div class="chart-wrap">
        <div class="rows-scroll">${{rowsHtml}}</div>
        <div class="xaxis-row">
          <div></div>
          <div>
            <div class="xaxis-ticks">${{ticksHtml}}</div>
            <div class="xaxis-title">${{esc(u.axisName)}}</div>
          </div>
        </div>
      </div>`;
  }}

  const otherLegend = otherVal > 0
    ? `<span class="lg-it"><span class="dot-other"></span>CXĐ: ${{fmtNum(otherVal / u.div, u.dec)}} ${{u.suffix}} (${{otherPct.toFixed(1)}}%)</span>`
    : '';
  const refFoot = p.refPrice > 0 ? `<span>TC: <b style="color:#f5c242">${{p.refPrice.toFixed(2)}}</b></span>` : '';

  const app = document.getElementById('app');
  app.innerHTML = `
    <div class="hdr-top">
      <div>
        <div class="hdr-title">${{esc(CHART_TITLE)}}</div>
        <div class="hdr-sub">
          Mã: <b>${{esc(p.symbol)}}</b>
          &nbsp;|&nbsp; Tổng KL: <b>${{fmtVolK(totVol)}} CP</b>
          &nbsp;|&nbsp; Tổng giá trị: <b>${{fmtNum(totVal / u.div, u.dec)}} ${{u.fullSuffix}}</b>
        </div>
      </div>
      <div class="hdr-tools">
        <div class="mini-ctrl">
          <span>Hiển thị</span>
          <select id="sel-topn">
            <option value="10" ${{st.topN === 10 ? 'selected' : ''}}>Top 10</option>
            <option value="12" ${{st.topN === 12 ? 'selected' : ''}}>Top 12</option>
            <option value="15" ${{st.topN === 15 ? 'selected' : ''}}>Top 15</option>
            <option value="20" ${{st.topN === 20 ? 'selected' : ''}}>Top 20</option>
            <option value="0" ${{st.topN === 0 ? 'selected' : ''}}>Tất cả</option>
          </select>
        </div>
        <div class="mini-ctrl">
          <span>Đơn vị</span>
          <select id="sel-unit">
            <option value="auto" ${{st.unit === 'auto' ? 'selected' : ''}}>Tự động</option>
            <option value="bn" ${{st.unit === 'bn' ? 'selected' : ''}}>tỷ VNĐ</option>
            <option value="tr" ${{st.unit === 'tr' ? 'selected' : ''}}>triệu VNĐ</option>
          </select>
        </div>
        <button class="mini-btn ${{st.sortBy === 'price' ? 'active' : ''}}" id="btn-sort-price">Giá ${{st.sortBy === 'price' ? (st.sortDir === 'desc' ? '↓' : '↑') : '⇅'}}</button>
        <button class="mini-btn ${{st.sortBy === 'total' ? 'active' : ''}}" id="btn-sort-total">Tổng ${{st.sortBy === 'total' ? (st.sortDir === 'desc' ? '↓' : '↑') : '⇅'}}</button>
      </div>
    </div>

    <div class="tf-row">
      <span class="tf-lbl">CHỌN KHUNG THỜI GIAN:</span>
      ${{pillsHtml}}
      ${{noteBadge}}
    </div>

    <div class="kpi-box">
      <div class="kpi-item">
        <div class="kpi-lbl">Tổng giá trị:</div>
        <div class="kpi-val">${{fmtNum(totVal / u.div, u.dec)}} ${{u.fullSuffix}}</div>
      </div>
      <div class="kpi-item">
        <div class="kpi-lbl">Mua chủ động:</div>
        <div class="kpi-val buy">${{fmtNum(buyVal / u.div, u.dec)}} ${{u.fullSuffix}} <span class="kpi-sub">(${{buyPct.toFixed(1)}}%)</span></div>
      </div>
      <div class="kpi-item">
        <div class="kpi-lbl">Bán chủ động:</div>
        <div class="kpi-val sell">${{fmtNum(sellVal / u.div, u.dec)}} ${{u.fullSuffix}} <span class="kpi-sub">(${{sellPct.toFixed(1)}}%)</span></div>
      </div>
      <div class="kpi-item">
        <div class="kpi-lbl">Mức giá tối đa (POC):</div>
        <div class="kpi-val poc">${{kpiPocMain}} <span class="kpi-sub muted">${{kpiPocSub}}</span></div>
      </div>
    </div>

    ${{chartHtml}}

    <div class="legend-foot">
      <div class="lg-group">
        <span class="lg-it"><span class="dot-buy"></span>Mua chủ động</span>
        <span class="lg-it"><span class="dot-sell"></span>Bán chủ động</span>
        ${{otherLegend}}
        <span class="lg-it"><span class="dot-va"></span>Value Area (~70% KL)</span>
      </div>
      <div class="lg-group">
        ${{refFoot}}
        <span>${{rows.length}}/${{allRows.length}} mức giá</span>
      </div>
    </div>
  `;

  // Bind controls
  app.querySelectorAll('button[data-act="tf"]').forEach((btn) => {{
    btn.addEventListener('click', () => {{
      st.activeKey = btn.dataset.val;
      render();
    }});
  }});

  const selTop = document.getElementById('sel-topn');
  if (selTop) {{
    selTop.addEventListener('change', () => {{
      st.topN = parseInt(selTop.value, 10);
      render();
    }});
  }}
  const selUnit = document.getElementById('sel-unit');
  if (selUnit) {{
    selUnit.addEventListener('change', () => {{
      st.unit = selUnit.value;
      render();
    }});
  }}
  const btnSP = document.getElementById('btn-sort-price');
  if (btnSP) {{
    btnSP.addEventListener('click', () => {{
      if (st.sortBy === 'price') st.sortDir = st.sortDir === 'desc' ? 'asc' : 'desc';
      else {{ st.sortBy = 'price'; st.sortDir = 'desc'; }}
      render();
    }});
  }}
  const btnST = document.getElementById('btn-sort-total');
  if (btnST) {{
    btnST.addEventListener('click', () => {{
      if (st.sortBy === 'total') st.sortDir = st.sortDir === 'desc' ? 'asc' : 'desc';
      else {{ st.sortBy = 'total'; st.sortDir = 'desc'; }}
      render();
    }});
  }}

  // Bind hover tooltips on rows
  app.querySelectorAll('.plot-row').forEach((el) => {{
    const ri = parseInt(el.dataset.ri, 10);
    const r = rows[ri];
    if (!r) return;
    el.addEventListener('mouseenter', (ev) => showTT(ev, p, r, u));
    el.addEventListener('mousemove', moveTT);
    el.addEventListener('mouseleave', hideTT);
  }});
}}

render();
</script>
</body>
</html>
"""
    components.html(doc, height=height, scrolling=False)

