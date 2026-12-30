"""
Plotly visualization library for the Stock & Market Liquidity Depth Dashboard.
Uses a cohesive dark institutional-terminal palette and modern Plotly 6/7-safe APIs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Cohesive terminal palette
BG_PAPER = "#0b0f17"
BG_PLOT = "#0f1522"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
TEXT_COLOR = "#e2e8f0"
MUTED_COLOR = "#94a3b8"

COLOR_BUY = "#00d084"
COLOR_BUY_SOFT = "rgba(0, 208, 132, 0.28)"
COLOR_SELL = "#ff4d6d"
COLOR_SELL_SOFT = "rgba(255, 77, 109, 0.28)"
COLOR_NEUTRAL = "#64748b"
COLOR_AMBER = "#f59e0b"
COLOR_CYAN = "#38bdf8"
COLOR_PURPLE = "#a78bfa"


def _apply_base_layout(fig: go.Figure, height: int = 440, title: str = "", margin=None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_COLOR, family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        title=dict(text=title, x=0.01, font=dict(size=15, color="#f8fafc")) if title else None,
        margin=margin or dict(l=52, r=28, t=48 if title else 24, b=42),
        hoverlabel=dict(bgcolor="#1e293b", bordercolor="#334155", font=dict(color="#f8fafc")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.22)")
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor="rgba(148,163,184,0.22)")
    return fig


# ---------------------------------------------------------------------------
# 1. Market-Wide Liquidity Charts
# ---------------------------------------------------------------------------

def plot_index_liquidity_history(df: pd.DataFrame, index_symbol: str = "VNINDEX") -> go.Figure:
    """Price + Volume bars (vs MA20/MA50) + Relative Volume ratio subchart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
    )

    # Volume bars colored by direction & burst highlight
    bar_colors = []
    for _, r in df.iterrows():
        is_burst = float(r.get("vol_ratio_ma20", 1.0)) >= 1.3
        if r.get("up_day", True):
            bar_colors.append("rgba(0, 208, 132, 0.85)" if is_burst else "rgba(0, 208, 132, 0.42)")
        else:
            bar_colors.append("rgba(255, 77, 109, 0.85)" if is_burst else "rgba(255, 77, 109, 0.42)")

    fig.add_trace(
        go.Bar(
            x=df["time"],
            y=df["volume"],
            name="KL khớp lệnh",
            marker_color=bar_colors,
            hovertemplate="Ngày: %{x|%d/%m/%Y}<br>KL: %{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["vol_ma20"],
            mode="lines",
            name="TB KL 20 phiên",
            line=dict(color=COLOR_AMBER, width=1.8),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["vol_ma50"],
            mode="lines",
            name="TB KL 50 phiên",
            line=dict(color=COLOR_PURPLE, width=1.3, dash="dot"),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["close"],
            mode="lines",
            name=f"Điểm {index_symbol}",
            line=dict(color=COLOR_CYAN, width=2.3),
            hovertemplate="Ngày: %{x|%d/%m/%Y}<br>Điểm: %{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    # Relative Volume Ratio (Vol / MA20)
    rv = df["vol_ratio_ma20"].fillna(0)
    rv_colors = [
        COLOR_AMBER if v >= 1.3 else (COLOR_BUY if v >= 1.0 else COLOR_NEUTRAL)
        for v in rv
    ]
    fig.add_trace(
        go.Bar(
            x=df["time"],
            y=rv,
            name="Hệ số KL / MA20",
            marker_color=rv_colors,
            hovertemplate="Ngày: %{x|%d/%m/%Y}<br>KL/MA20: %{y:.2f}x<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="rgba(226,232,240,0.4)", line_width=1, row=2, col=1)
    fig.add_hline(y=1.3, line_dash="dot", line_color=COLOR_AMBER, line_width=1.2, row=2, col=1)

    _apply_base_layout(fig, height=500, title=f"{index_symbol} — Xu hướng Điểm số & Độ sâu Thanh khoản Lịch sử")
    fig.update_yaxes(title_text="Khối lượng", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Điểm số", showgrid=False, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="KL / MA20", row=2, col=1)
    return fig


def plot_intraday_volume_pacing(pacing_df: pd.DataFrame, meta: dict, index_symbol: str = "VNINDEX") -> go.Figure:
    """Cumulative intraday liquidity pacing curve vs N-session historical band & average."""
    fig = go.Figure()

    if pacing_df["max_cum_vol"].notna().any() and pacing_df["min_cum_vol"].notna().any():
        band_df = pacing_df.dropna(subset=["max_cum_vol", "min_cum_vol"])
        fig.add_trace(
            go.Scatter(
                x=band_df["hm"],
                y=band_df["max_cum_vol"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=band_df["hm"],
                y=band_df["min_cum_vol"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(148, 163, 184, 0.14)",
                name="Biên độ min–max N phiên",
                hoverinfo="skip",
            )
        )

    if pacing_df["avg_cum_vol"].notna().any():
        avg_df = pacing_df.dropna(subset=["avg_cum_vol"])
        fig.add_trace(
            go.Scatter(
                x=avg_df["hm"],
                y=avg_df["avg_cum_vol"],
                mode="lines",
                name=f"TB {meta.get('sessions_compared', 'N')} phiên trước",
                line=dict(color=COLOR_AMBER, width=2, dash="dash"),
                hovertemplate="Giờ %{x}<br>TB lũy kế: %{y:,.0f}<extra></extra>",
            )
        )

    if pacing_df["prev1_cum_vol"].notna().any():
        p1 = pacing_df.dropna(subset=["prev1_cum_vol"])
        fig.add_trace(
            go.Scatter(
                x=p1["hm"],
                y=p1["prev1_cum_vol"],
                mode="lines",
                name="Phiên liền trước",
                line=dict(color=COLOR_PURPLE, width=1.5, dash="dot"),
                hovertemplate="Giờ %{x}<br>Phiên trước: %{y:,.0f}<extra></extra>",
            )
        )

    if pacing_df["today_cum_vol"].notna().any():
        td = pacing_df.dropna(subset=["today_cum_vol"])
        fig.add_trace(
            go.Scatter(
                x=td["hm"],
                y=td["today_cum_vol"],
                mode="lines+markers",
                marker=dict(size=4),
                name=f"Phiên {meta.get('latest_date', 'hiện tại')}",
                line=dict(color=COLOR_CYAN, width=3),
                hovertemplate="Giờ %{x}<br>Lũy kế hôm nay: %{y:,.0f}<extra></extra>",
            )
        )

    _apply_base_layout(fig, height=390, title=f"Tốc độ Khớp lệnh Lũy kế Trong phiên — {index_symbol}")
    fig.update_xaxes(title_text="Khung giờ phiên", nticks=12)
    fig.update_yaxes(title_text="Khối lượng lũy kế")
    return fig


def plot_market_breadth_liquidity(breadth: dict) -> go.Figure:
    """Compare breadth by count vs liquidity-weighted value flow (tỷ VNĐ)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.28,
        subplot_titles=("Độ rộng theo SỐ LƯỢNG mã", "Độ rộng theo DÒNG TIỀN (GTGD - tỷ VNĐ)"),
    )

    adv_c = breadth.get("advancers", 0)
    unc_c = breadth.get("unchanged", 0)
    dec_c = breadth.get("decliners", 0)

    for val, name, color in [
        (adv_c, "Tăng / Trần", COLOR_BUY),
        (unc_c, "Tham chiếu", COLOR_AMBER),
        (dec_c, "Giảm / Sàn", COLOR_SELL),
    ]:
        fig.add_trace(
            go.Bar(
                y=["Số mã"],
                x=[val],
                name=name,
                orientation="h",
                marker_color=color,
                text=[f"{val}"],
                textposition="inside",
                showlegend=True,
                legendgroup=name,
            ),
            row=1,
            col=1,
        )

    adv_v = breadth.get("value_advancers_bn", 0.0)
    unc_v = breadth.get("value_unchanged_bn", 0.0)
    dec_v = breadth.get("value_decliners_bn", 0.0)
    tot_v = max(adv_v + unc_v + dec_v, 1e-9)

    for val, name, color in [
        (adv_v, "Tăng / Trần", COLOR_BUY),
        (unc_v, "Tham chiếu", COLOR_AMBER),
        (dec_v, "Giảm / Sàn", COLOR_SELL),
    ]:
        pct = val / tot_v * 100.0
        fig.add_trace(
            go.Bar(
                y=["GTGD"],
                x=[val],
                name=name,
                orientation="h",
                marker_color=color,
                text=[f"{val:,.0f} tỷ ({pct:.0f}%)"] if pct >= 8 else "",
                textposition="inside",
                showlegend=False,
                legendgroup=name,
            ),
            row=2,
            col=1,
        )

    fig.update_layout(barmode="stack")
    _apply_base_layout(fig, height=270, margin=dict(l=64, r=24, t=42, b=28))
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_xaxes(title_text="Tỷ VNĐ", row=2, col=1)
    return fig


def plot_sector_liquidity_treemap(board_df: pd.DataFrame, color_metric: str = "change_pct") -> go.Figure:
    """Treemap Sector -> Symbol sized by matched value (GTGD tỷ VNĐ)."""
    df = board_df.copy()
    df = df[df["accumulated_value_bn"] > 0].copy()
    if df.empty:
        df = board_df.copy()
        df["accumulated_value_bn"] = df["accumulated_volume"].clip(lower=1.0)

    if color_metric == "orderbook_imbalance":
        color_label = "OBI (-1 đến +1)"
        cmin, cmax, cmid = -0.6, 0.6, 0.0
        colorscale = [[0.0, "#ff4d6d"], [0.5, "#334155"], [1.0, "#00d084"]]
        c_vals = df["orderbook_imbalance"]
    elif color_metric == "foreign_net_value_bn":
        color_label = "NN ròng (tỷ)"
        lim = max(float(np.abs(df["foreign_net_value_bn"]).quantile(0.92)), 1.0)
        cmin, cmax, cmid = -lim, lim, 0.0
        colorscale = [[0.0, "#ff4d6d"], [0.5, "#334155"], [1.0, "#38bdf8"]]
        c_vals = df["foreign_net_value_bn"]
    else:
        color_label = "% Thay đổi"
        cmin, cmax, cmid = -5.0, 5.0, 0.0
        colorscale = [[0.0, "#dc2626"], [0.35, "#991b1b"], [0.5, "#334155"], [0.65, "#059669"], [1.0, "#00d084"]]
        c_vals = df["change_pct"]

    # Build hierarchical labels for plotly.graph_objects.Treemap
    ids, labels, parents, values, colors, hover_texts = [], [], [], [], [], []
    root_id = "Thị trường"
    ids.append(root_id)
    labels.append("Toàn Rổ")
    parents.append("")
    values.append(float(df["accumulated_value_bn"].sum()))
    colors.append(0.0)
    hover_texts.append(f"Tổng GTGD: {df['accumulated_value_bn'].sum():,.1f} tỷ VNĐ")

    for sec, grp in df.groupby("sector"):
        sec_val = float(grp["accumulated_value_bn"].sum())
        sec_w_color = float((c_vals.loc[grp.index] * grp["accumulated_value_bn"]).sum() / max(sec_val, 1e-9))
        sec_id = f"SEC::{sec}"
        ids.append(sec_id)
        labels.append(sec)
        parents.append(root_id)
        values.append(sec_val)
        colors.append(sec_w_color)
        hover_texts.append(
            f"<b>{sec}</b><br>GTGD: {sec_val:,.1f} tỷ<br>Số mã: {len(grp)}<br>{color_label}: {sec_w_color:+.2f}"
        )

    for idx, r in df.iterrows():
        sym = r["symbol"]
        cv = float(c_vals.loc[idx])
        ids.append(f"SYM::{sym}")
        labels.append(f"{sym}<br>{r['change_pct']:+.2f}%")
        parents.append(f"SEC::{r['sector']}")
        values.append(float(r["accumulated_value_bn"]))
        colors.append(cv)
        hover_texts.append(
            f"<b>{sym}</b> ({r['sector']})<br>"
            f"Giá: {r['match_price']:,.2f}k ({r['change_pct']:+.2f}%)<br>"
            f"GTGD: {r['accumulated_value_bn']:,.1f} tỷ VNĐ<br>"
            f"KL: {r['accumulated_volume']:,.0f}<br>"
            f"OBI Sổ lệnh: {r['orderbook_imbalance']:+.2f}<br>"
            f"NN ròng: {r['foreign_net_value_bn']:+,.1f} tỷ"
        )

    fig = go.Figure(
        go.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            marker=dict(
                colors=colors,
                colorscale=colorscale,
                cmin=cmin,
                cmax=cmax,
                cmid=cmid,
                colorbar=dict(title=dict(text=color_label, font=dict(color=TEXT_COLOR)), thickness=14),
                line=dict(color=BG_PAPER, width=1.5),
            ),
            textinfo="label+value",
            texttemplate="<b>%{label}</b><br>%{value:,.0f} tỷ",
            hovertext=hover_texts,
            hovertemplate="%{hovertext}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=500, title="Bản đồ Nhiệt Thanh khoản theo Ngành & Cổ phiếu (Kích thước = GTGD tỷ VNĐ)")
    fig.update_layout(margin=dict(l=8, r=8, t=46, b=8))
    return fig


def plot_top_liquidity_bars(board_df: pd.DataFrame, top_n: int = 15, metric: str = "accumulated_value_bn") -> go.Figure:
    """Horizontal ranked bar chart of top liquid / unusual / foreign-flow stocks."""
    df = board_df.copy()
    if metric == "foreign_net_value_bn":
        # Show top net buy & top net sell combined
        top_pos = df.nlargest(max(top_n // 2, 5), "foreign_net_value_bn")
        top_neg = df.nsmallest(max(top_n // 2, 5), "foreign_net_value_bn")
        sub = pd.concat([top_pos, top_neg]).drop_duplicates("symbol").sort_values("foreign_net_value_bn")
        colors = [COLOR_CYAN if v >= 0 else COLOR_SELL for v in sub[metric]]
        title = "Top Cổ phiếu Khối ngoại Mua / Bán Ròng (tỷ VNĐ)"
        x_label = "Giá trị ròng (tỷ VNĐ)"
        text = [f"{v:+,.1f} tỷ" for v in sub[metric]]
    elif metric == "rel_vol_2w":
        sub = df.dropna(subset=["rel_vol_2w"]).nlargest(top_n, "rel_vol_2w").sort_values("rel_vol_2w")
        colors = [COLOR_AMBER if v >= 1.5 else (COLOR_BUY if v >= 1.0 else COLOR_NEUTRAL) for v in sub[metric]]
        title = f"Top {top_n} Cổ phiếu Đột biến Khối lượng (so với TB 2 tuần)"
        x_label = "Hệ số KL / TB 2 tuần"
        text = [f"{v:.2f}x" for v in sub[metric]]
    else:
        sub = df.nlargest(top_n, "accumulated_value_bn").sort_values("accumulated_value_bn")
        colors = [COLOR_BUY if ch > 0 else (COLOR_SELL if ch < 0 else COLOR_AMBER) for ch in sub["change_pct"]]
        title = f"Top {top_n} Cổ phiếu Thanh khoản Cao nhất (GTGD tỷ VNĐ)"
        x_label = "Giá trị giao dịch (tỷ VNĐ)"
        text = [f"{v:,.0f} tỷ" for v in sub[metric]]

    fig = go.Figure(
        go.Bar(
            y=sub["symbol"],
            x=sub[metric],
            orientation="h",
            marker_color=colors,
            text=text,
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Giá trị: %{x:,.2f}<extra></extra>",
        )
    )
    _apply_base_layout(fig, height=440, title=title, margin=dict(l=54, r=60, t=46, b=36))
    fig.update_xaxes(title_text=x_label)
    return fig


# ---------------------------------------------------------------------------
# 2. Orderbook Depth (Độ sâu Sổ lệnh) Charts
# ---------------------------------------------------------------------------

def plot_orderbook_depth_curve(ladder_df: pd.DataFrame, symbol: str, match_price: float = None) -> go.Figure:
    """Cumulative bid/ask orderbook depth curve (classic exchange terminal style)."""
    fig = go.Figure()
    if ladder_df.empty:
        return _apply_base_layout(fig, height=380, title=f"Chưa có dữ liệu sổ lệnh cho {symbol}")

    bids = ladder_df[ladder_df["side"] == "BID"].dropna(subset=["price"]).sort_values("price", ascending=True)
    asks = ladder_df[ladder_df["side"] == "ASK"].dropna(subset=["price"]).sort_values("price", ascending=True)

    # For bid curve: cumulative sums increase as price drops from best bid -> lowest bid
    if not bids.empty:
        b_desc = bids.sort_values("price", ascending=False).copy()
        b_desc["cum_from_mid"] = b_desc["volume"].cumsum()
        b_plot = b_desc.sort_values("price", ascending=True)
        fig.add_trace(
            go.Scatter(
                x=b_plot["price"],
                y=b_plot["cum_from_mid"],
                mode="lines+markers",
                line=dict(color=COLOR_BUY, width=2.5, shape="hv"),
                marker=dict(size=7),
                fill="tozeroy",
                fillcolor=COLOR_BUY_SOFT,
                name="Độ sâu Đặt MUA (Bid)",
                hovertemplate="Giá Bid: %{x:,.2f}k<br>KL lũy kế: %{y:,.0f}<extra></extra>",
            )
        )

    if not asks.empty:
        a_asc = asks.sort_values("price", ascending=True).copy()
        a_asc["cum_from_mid"] = a_asc["volume"].cumsum()
        fig.add_trace(
            go.Scatter(
                x=a_asc["price"],
                y=a_asc["cum_from_mid"],
                mode="lines+markers",
                line=dict(color=COLOR_SELL, width=2.5, shape="hv"),
                marker=dict(size=7),
                fill="tozeroy",
                fillcolor=COLOR_SELL_SOFT,
                name="Độ sâu Đặt BÁN (Ask)",
                hovertemplate="Giá Ask: %{x:,.2f}k<br>KL lũy kế: %{y:,.0f}<extra></extra>",
            )
        )

    if match_price and match_price > 0:
        fig.add_vline(
            x=match_price,
            line_dash="dash",
            line_color=COLOR_CYAN,
            line_width=1.6,
            annotation_text=f"Khớp: {match_price:,.2f}k",
            annotation_position="top",
            annotation_font_color=COLOR_CYAN,
        )

    _apply_base_layout(fig, height=380, title=f"Đường cong Độ sâu Sổ lệnh Lũy kế — {symbol}")
    fig.update_xaxes(title_text="Mức giá (1,000 VNĐ)")
    fig.update_yaxes(title_text="Tổng KL chờ khớp lũy kế")
    return fig


def plot_orderbook_dom_ladder(ladder_df: pd.DataFrame, symbol: str) -> go.Figure:
    """Horizontal Depth-of-Market (DOM) ladder showing bid vs ask resting walls."""
    fig = go.Figure()
    if ladder_df.empty:
        return _apply_base_layout(fig, height=380, title=f"Chưa có dữ liệu DOM cho {symbol}")

    bids = ladder_df[ladder_df["side"] == "BID"].sort_values("level", ascending=True)
    asks = ladder_df[ladder_df["side"] == "ASK"].sort_values("level", ascending=True)

    # Combine price levels as ordered labels (asks highest -> lowest, bids highest -> lowest)
    ask_rows = asks.sort_values("price", ascending=True) if asks["price"].notna().any() else asks
    bid_rows = bids.sort_values("price", ascending=True) if bids["price"].notna().any() else bids

    y_labels, bid_vals, ask_vals, b_txt, a_txt = [], [], [], [], []
    for _, r in bid_rows.iterrows():
        lbl = f"BID {int(r['level'])} | {r['price']:,.2f}" if pd.notna(r["price"]) else f"BID {int(r['level'])}"
        y_labels.append(lbl)
        bid_vals.append(-float(r["volume"]))  # Left side
        ask_vals.append(0.0)
        b_txt.append(f"{r['volume']:,.0f} ({r['pct_of_side']:.0f}%)")
        a_txt.append("")
    for _, r in ask_rows.iterrows():
        lbl = f"ASK {int(r['level'])} | {r['price']:,.2f}" if pd.notna(r["price"]) else f"ASK {int(r['level'])}"
        y_labels.append(lbl)
        bid_vals.append(0.0)
        ask_vals.append(float(r["volume"]))  # Right side
        b_txt.append("")
        a_txt.append(f"{r['volume']:,.0f} ({r['pct_of_side']:.0f}%)")

    max_v = max(max(abs(v) for v in bid_vals), max(abs(v) for v in ask_vals), 1.0) * 1.32

    fig.add_trace(
        go.Bar(
            y=y_labels,
            x=bid_vals,
            orientation="h",
            name="Chờ Mua (Bid)",
            marker_color=COLOR_BUY,
            text=b_txt,
            textposition="outside",
            hovertemplate="%{y}<br>KL Bid: %{text}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=y_labels,
            x=ask_vals,
            orientation="h",
            name="Chờ Bán (Ask)",
            marker_color=COLOR_SELL,
            text=a_txt,
            textposition="outside",
            hovertemplate="%{y}<br>KL Ask: %{text}<extra></extra>",
        )
    )

    fig.update_layout(barmode="overlay")
    fig.add_vline(x=0, line_color="rgba(226,232,240,0.35)", line_width=1.2)
    _apply_base_layout(fig, height=380, title=f"Thang Sổ lệnh DOM (Bid ↔ Ask) — {symbol}", margin=dict(l=110, r=36, t=46, b=36))
    fig.update_xaxes(range=[-max_v, max_v], showticklabels=False, title_text="← Tường Mua (Bid) | Tường Bán (Ask) →")
    return fig


def plot_orderbook_imbalance_bars(board_df: pd.DataFrame, top_n: int = 25) -> go.Figure:
    """Ranked Orderbook Imbalance (OBI) across basket stocks."""
    df = board_df.copy()
    df = df[(df["total_bid_vol"] + df["total_ask_vol"]) > 0].copy()
    if df.empty:
        return _apply_base_layout(go.Figure(), height=420, title="Chưa có dữ liệu mất cân bằng sổ lệnh")

    if len(df) > top_n:
        half = max(top_n // 2, 8)
        sub = pd.concat([df.nlargest(half, "orderbook_imbalance"), df.nsmallest(half, "orderbook_imbalance")]).drop_duplicates("symbol")
    else:
        sub = df
    sub = sub.sort_values("orderbook_imbalance", ascending=True)

    colors = [COLOR_BUY if v >= 0 else COLOR_SELL for v in sub["orderbook_imbalance"]]
    fig = go.Figure(
        go.Bar(
            y=sub["symbol"],
            x=sub["orderbook_imbalance"] * 100.0,
            orientation="h",
            marker_color=colors,
            text=[f"{v*100:+.1f}%" for v in sub["orderbook_imbalance"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "OBI: %{x:+.1f}%<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_color="rgba(226,232,240,0.4)", line_width=1)
    _apply_base_layout(fig, height=max(400, len(sub) * 20), title="Mất cân bằng Sổ lệnh (OBI = (Bid − Ask)/(Bid + Ask))", margin=dict(l=56, r=56, t=46, b=36))
    fig.update_xaxes(title_text="OBI (%)", range=[-115, 115])
    return fig


def plot_imbalance_vs_change_scatter(board_df: pd.DataFrame) -> go.Figure:
    """Bubble scatter mapping Orderbook Imbalance vs Price Change %, sized by GTGD."""
    df = board_df.copy()
    if df.empty:
        return _apply_base_layout(go.Figure(), height=480, title="Chưa có dữ liệu")

    val_s = df["accumulated_value_bn"].clip(lower=1.0)
    sizes = np.clip(np.sqrt(val_s) * 2.6, 10, 56)

    fig = go.Figure(
        go.Scatter(
            x=df["orderbook_imbalance"] * 100.0,
            y=df["change_pct"],
            mode="markers+text",
            text=df["symbol"],
            textposition="top center",
            textfont=dict(size=10, color="#e2e8f0"),
            marker=dict(
                size=sizes,
                color=df["foreign_net_value_bn"],
                colorscale=[[0.0, "#ff4d6d"], [0.5, "#94a3b8"], [1.0, "#38bdf8"]],
                cmid=0.0,
                showscale=True,
                colorbar=dict(title=dict(text="NN ròng (tỷ)", font=dict(color=TEXT_COLOR)), thickness=14),
                line=dict(color="#f8fafc", width=0.8),
                opacity=0.88,
            ),
            customdata=np.stack([
                df["sector"],
                df["match_price"],
                df["accumulated_value_bn"],
                df["foreign_net_value_bn"],
                df["total_bid_vol"],
                df["total_ask_vol"],
            ], axis=-1),
            hovertemplate=(
                "<b>%{text}</b> (%{customdata[0]})<br>"
                "Giá: %{customdata[1]:,.2f}k (%{y:+.2f}%)<br>"
                "OBI: %{x:+.1f}%<br>"
                "GTGD: %{customdata[2]:,.1f} tỷ<br>"
                "NN ròng: %{customdata[3]:+,.1f} tỷ<br>"
                "Bid/Ask: %{customdata[4]:,.0f} / %{customdata[5]:,.0f}<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color="rgba(148,163,184,0.45)", line_width=1)
    fig.add_vline(x=0, line_dash="dash", line_color="rgba(148,163,184,0.45)", line_width=1)

    # Quadrant helper labels
    fig.add_annotation(x=0.98, y=0.97, xref="paper", yref="paper", text="Kéo giá + Cầu dày", showarrow=False, font=dict(color=COLOR_BUY, size=11))
    fig.add_annotation(x=0.02, y=0.97, xref="paper", yref="paper", text="Tăng nhưng Áp lực Ask", showarrow=False, font=dict(color=COLOR_AMBER, size=11))
    fig.add_annotation(x=0.98, y=0.03, xref="paper", yref="paper", text="Giảm nhưng Cầu đỡ dày", showarrow=False, font=dict(color=COLOR_CYAN, size=11))
    fig.add_annotation(x=0.02, y=0.03, xref="paper", yref="paper", text="Bán tháo + Cung dày", showarrow=False, font=dict(color=COLOR_SELL, size=11))

    _apply_base_layout(fig, height=500, title="Ma trận Thanh khoản: Mất cân bằng Sổ lệnh (OBI) vs Biến động Giá")
    fig.update_xaxes(title_text="Orderbook Imbalance (%)  [← Thiên Bán | Thiên Mua →]")
    fig.update_yaxes(title_text="Thay đổi giá (%)")
    return fig


# ---------------------------------------------------------------------------
# 3. Advanced Volume Profile, CVD/VWAP & Multi-Session Heatmap
# ---------------------------------------------------------------------------

def plot_volume_profile_advanced(
    profile_df: pd.DataFrame,
    summary: dict,
    symbol: str,
    metric_mode: str = "value",
    money_unit: str = "tỷ",
) -> go.Figure:
    """Two-panel Volume Profile: (Left) Buy/Sell/Other + POC + VAH/VAL, (Right) Delta per price."""
    if metric_mode == "value":
        scale_col_b, scale_col_s, scale_col_o, scale_col_d = (
            ("buy_value_bn", "sell_value_bn", "other_value_bn", "delta_value_bn")
            if money_unit == "tỷ"
            else (
                ("buy_value_tr", "sell_value_tr", "other_value_tr", "delta_value_tr")
                if money_unit == "triệu"
                else ("buy_value_vnd", "sell_value_vnd", "other_value_vnd", "delta_value_vnd")
            )
        )
        unit_txt = f"{money_unit} VNĐ"
        left_title = f"Giá trị Tiền Mua/Bán theo Mức giá ({unit_txt}) — {symbol}"
        x_left = f"Giá trị ({unit_txt})"
        x_right = f"Delta tiền ({unit_txt})"
        fmt = ",.2f" if money_unit == "tỷ" else (",.1f" if money_unit == "triệu" else ",.0f")
    elif metric_mode == "orders":
        scale_col_b, scale_col_s, scale_col_o, scale_col_d = (
            "buy_trade_count", "sell_trade_count", "other_trade_count", "delta_orders"
        )
        unit_txt = "lệnh"
        left_title = f"Số lượng Lệnh Mua/Bán theo Mức giá — {symbol}"
        x_left = "Số lượng lệnh"
        x_right = "Delta lệnh"
        fmt = ",.0f"
    else:
        scale_col_b, scale_col_s, scale_col_o, scale_col_d = (
            "buy_volume", "sell_volume", "other_volume", "delta"
        )
        unit_txt = "cp"
        left_title = f"Khối lượng Mua/Bán theo Mức giá (cp) — {symbol}"
        x_left = "Khối lượng khớp (cp)"
        x_right = "Delta KL (cp)"
        fmt = ",.0f"

    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.05,
        column_widths=[0.66, 0.34],
        subplot_titles=(left_title, "Delta Chủ động (Mua − Bán)"),
    )

    prices = profile_df["price"]
    vah = summary.get("vah")
    val = summary.get("val")
    poc = summary.get("poc_price")
    vwap = summary.get("vwap")

    if vah is not None and val is not None:
        fig.add_hrect(y0=val, y1=vah, fillcolor="rgba(56, 189, 248, 0.08)", line_width=0, layer="below", row=1, col=1)
        fig.add_hrect(y0=val, y1=vah, fillcolor="rgba(56, 189, 248, 0.05)", line_width=0, layer="below", row=1, col=2)

    b_vals = profile_df[scale_col_b] if scale_col_b in profile_df else pd.Series(0, index=profile_df.index)
    s_vals = profile_df[scale_col_s] if scale_col_s in profile_df else pd.Series(0, index=profile_df.index)
    o_vals = profile_df[scale_col_o] if scale_col_o in profile_df else pd.Series(0, index=profile_df.index)
    d_vals = profile_df[scale_col_d] if scale_col_d in profile_df else (b_vals - s_vals)

    fig.add_trace(
        go.Bar(
            y=prices, x=b_vals, name="Mua chủ động", orientation="h", marker_color=COLOR_BUY,
            hovertemplate=f"Giá %{{y:,.2f}}k<br>Mua: %{{x:{fmt}}} {unit_txt}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            y=prices, x=s_vals, name="Bán chủ động", orientation="h", marker_color=COLOR_SELL,
            hovertemplate=f"Giá %{{y:,.2f}}k<br>Bán: %{{x:{fmt}}} {unit_txt}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            y=prices, x=o_vals, name="Khác (ATO/ATC)", orientation="h", marker_color=COLOR_NEUTRAL,
            hovertemplate=f"Giá %{{y:,.2f}}k<br>Khác: %{{x:{fmt}}} {unit_txt}<extra></extra>",
        ),
        row=1, col=1,
    )

    delta_colors = [COLOR_BUY if d >= 0 else COLOR_SELL for d in d_vals]
    fig.add_trace(
        go.Bar(
            y=prices, x=d_vals, name="Delta (Mua−Bán)", orientation="h", marker_color=delta_colors,
            showlegend=False,
            hovertemplate=f"Giá %{{y:,.2f}}k<br>Delta: %{{x:+{fmt}}} {unit_txt}<extra></extra>",
        ),
        row=1, col=2,
    )
    fig.add_vline(x=0, line_color="rgba(226,232,240,0.4)", line_width=1, row=1, col=2)

    if poc is not None:
        fig.add_hline(y=poc, line_color=COLOR_AMBER, line_width=2.2, annotation_text=f"POC {poc:,.2f}", annotation_position="right", annotation_font_color=COLOR_AMBER, row=1, col=1)
        fig.add_hline(y=poc, line_color=COLOR_AMBER, line_width=1.4, line_dash="dot", row=1, col=2)
    if vah is not None:
        fig.add_hline(y=vah, line_color=COLOR_CYAN, line_width=1.3, line_dash="dash", annotation_text=f"VAH {vah:,.2f}", annotation_position="top right", annotation_font_color=COLOR_CYAN, row=1, col=1)
    if val is not None:
        fig.add_hline(y=val, line_color=COLOR_CYAN, line_width=1.3, line_dash="dash", annotation_text=f"VAL {val:,.2f}", annotation_position="bottom right", annotation_font_color=COLOR_CYAN, row=1, col=1)
    if vwap is not None:
        fig.add_hline(y=vwap, line_color=COLOR_PURPLE, line_width=1.4, line_dash="dot", annotation_text=f"VWAP {vwap:,.2f}", annotation_position="left", annotation_font_color=COLOR_PURPLE, row=1, col=1)

    fig.update_layout(barmode="stack")
    _apply_base_layout(fig, height=max(490, min(740, len(profile_df) * 19 + 180)), margin=dict(l=58, r=28, t=54, b=40))
    fig.update_yaxes(title_text="Mức giá (1,000 VNĐ)", row=1, col=1)
    fig.update_xaxes(title_text=x_left, row=1, col=1)
    fig.update_xaxes(title_text=x_right, row=1, col=2)
    return fig


def plot_two_sided_liquidity_depth(
    profile_df: pd.DataFrame,
    summary: dict,
    symbol: str,
    metric_mode: str = "value",
    money_unit: str = "tỷ",
) -> go.Figure:
    """
    Mirrored two-sided Butterfly chart: BUY side (left, green) vs SELL side (right, red)
    at every price level. Hover displays money + volume + order count + avg order size.
    """
    fig = go.Figure()
    if profile_df.empty:
        return _apply_base_layout(fig, height=440, title=f"Chưa có dữ liệu cho {symbol}")

    df = profile_df.sort_values("price", ascending=True).copy()
    if metric_mode == "value":
        if money_unit == "tỷ":
            b_col, s_col, unit_lbl, fmt = "buy_value_bn", "sell_value_bn", "tỷ VNĐ", ",.2f"
        elif money_unit == "triệu":
            b_col, s_col, unit_lbl, fmt = "buy_value_tr", "sell_value_tr", "triệu VNĐ", ",.1f"
        else:
            b_col, s_col, unit_lbl, fmt = "buy_value_vnd", "sell_value_vnd", "VNĐ", ",.0f"
        title = f"Thanh khoản 2 Bên MUA ↔ BÁN theo Số tiền ({unit_lbl}) — {symbol}"
    elif metric_mode == "orders":
        b_col, s_col, unit_lbl, fmt = "buy_trade_count", "sell_trade_count", "lệnh", ",.0f"
        title = f"Thanh khoản 2 Bên MUA ↔ BÁN theo Số lượng Lệnh — {symbol}"
    else:
        b_col, s_col, unit_lbl, fmt = "buy_volume", "sell_volume", "cp", ",.0f"
        title = f"Thanh khoản 2 Bên MUA ↔ BÁN theo Khối lượng (cp) — {symbol}"

    buy_vals = df[b_col].fillna(0.0).to_numpy(dtype=float)
    sell_vals = df[s_col].fillna(0.0).to_numpy(dtype=float)
    max_side = max(float(buy_vals.max()) if len(buy_vals) else 0.0, float(sell_vals.max()) if len(sell_vals) else 0.0, 1.0)
    x_lim = max_side * 1.28

    vah = summary.get("vah")
    val = summary.get("val")
    poc = summary.get("poc_price")
    vwap = summary.get("vwap")

    if vah is not None and val is not None:
        fig.add_hrect(y0=val, y1=vah, fillcolor="rgba(56, 189, 248, 0.07)", line_width=0, layer="below")

    def _safe_arr(col):
        return df[col].fillna(0.0).to_numpy(dtype=float) if col in df.columns else np.zeros(len(df))

    # Build rich customdata for hover on both sides
    buy_custom = np.stack([
        buy_vals,
        _safe_arr("buy_value_bn"),
        _safe_arr("buy_volume"),
        _safe_arr("buy_trade_count"),
        _safe_arr("avg_buy_order_tr"),
    ], axis=-1)
    sell_custom = np.stack([
        sell_vals,
        _safe_arr("sell_value_bn"),
        _safe_arr("sell_volume"),
        _safe_arr("sell_trade_count"),
        _safe_arr("avg_sell_order_tr"),
    ], axis=-1)

    buy_labels = [
        f"{v:{fmt}}" if v >= max_side * 0.12 else ""
        for v in buy_vals
    ]
    sell_labels = [
        f"{v:{fmt}}" if v >= max_side * 0.12 else ""
        for v in sell_vals
    ]

    fig.add_trace(
        go.Bar(
            y=df["price"],
            x=-buy_vals,
            orientation="h",
            name="Bên MUA chủ động",
            marker=dict(color=COLOR_BUY, line=dict(color="rgba(0,0,0,0.2)", width=0.5)),
            text=buy_labels,
            textposition="outside",
            textfont=dict(color=COLOR_BUY, size=10),
            customdata=buy_custom,
            hovertemplate=(
                "<b>Giá %{y:,.2f}k — BÊN MUA</b><br>"
                f"Giá trị chọn: %{{customdata[0]:{fmt}}} {unit_lbl}<br>"
                "Tiền Mua: %{customdata[1]:,.2f} tỷ VNĐ<br>"
                "KL Mua: %{customdata[2]:,.0f} cp<br>"
                "Số lệnh Mua: %{customdata[3]:,.0f} lệnh<br>"
                "TB/lệnh: %{customdata[4]:,.1f} triệu VNĐ<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            y=df["price"],
            x=sell_vals,
            orientation="h",
            name="Bên BÁN chủ động",
            marker=dict(color=COLOR_SELL, line=dict(color="rgba(0,0,0,0.2)", width=0.5)),
            text=sell_labels,
            textposition="outside",
            textfont=dict(color=COLOR_SELL, size=10),
            customdata=sell_custom,
            hovertemplate=(
                "<b>Giá %{y:,.2f}k — BÊN BÁN</b><br>"
                f"Giá trị chọn: %{{customdata[0]:{fmt}}} {unit_lbl}<br>"
                "Tiền Bán: %{customdata[1]:,.2f} tỷ VNĐ<br>"
                "KL Bán: %{customdata[2]:,.0f} cp<br>"
                "Số lệnh Bán: %{customdata[3]:,.0f} lệnh<br>"
                "TB/lệnh: %{customdata[4]:,.1f} triệu VNĐ<extra></extra>"
            ),
        )
    )

    if poc is not None:
        fig.add_hline(y=poc, line_color=COLOR_AMBER, line_width=2.0, annotation_text=f"POC {poc:,.2f}", annotation_position="top right", annotation_font_color=COLOR_AMBER)
    if vah is not None:
        fig.add_hline(y=vah, line_color=COLOR_CYAN, line_width=1.2, line_dash="dash", annotation_text=f"VAH {vah:,.2f}", annotation_position="top left", annotation_font_color=COLOR_CYAN)
    if val is not None:
        fig.add_hline(y=val, line_color=COLOR_CYAN, line_width=1.2, line_dash="dash", annotation_text=f"VAL {val:,.2f}", annotation_position="bottom left", annotation_font_color=COLOR_CYAN)
    if vwap is not None:
        fig.add_hline(y=vwap, line_color=COLOR_PURPLE, line_width=1.3, line_dash="dot", annotation_text=f"VWAP {vwap:,.2f}", annotation_position="bottom right", annotation_font_color=COLOR_PURPLE)

    fig.add_vline(x=0, line_color="rgba(226,232,240,0.45)", line_width=1.2)
    fig.update_layout(barmode="overlay")

    # Symmetric tick labels showing positive magnitude on both sides
    ticks = np.linspace(-max_side, max_side, 7)
    tick_text = [f"{abs(t):,.1f}" if metric_mode == "value" and money_unit in ("tỷ", "triệu") else f"{abs(t):,.0f}" for t in ticks]
    fig.update_xaxes(
        range=[-x_lim, x_lim],
        tickvals=ticks,
        ticktext=tick_text,
        title_text=f"← BÊN MUA ({unit_lbl})   |   BÊN BÁN ({unit_lbl}) →",
    )
    fig.update_yaxes(title_text="Mức giá (1,000 VNĐ)")
    _apply_base_layout(fig, height=max(500, min(780, len(df) * 20 + 180)), title=title, margin=dict(l=64, r=42, t=54, b=46))
    return fig


def plot_order_count_profile(profile_df: pd.DataFrame, symbol: str) -> go.Figure:
    """Two-panel chart: (Left) Order counts Buy vs Sell, (Right) Avg Order Value (triệu VNĐ/lệnh)."""
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.06,
        column_widths=[0.52, 0.48],
        subplot_titles=(f"Số lượng Lệnh Mua/Bán — {symbol}", "Giá trị TB / 1 Lệnh (triệu VNĐ)"),
    )
    df = profile_df.sort_values("price", ascending=True)
    y = df["price"]

    fig.add_trace(
        go.Bar(
            y=y, x=df["buy_trade_count"], name="Số lệnh Mua", orientation="h", marker_color=COLOR_BUY,
            hovertemplate="Giá %{y:,.2f}k<br>Lệnh Mua: %{x:,.0f}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            y=y, x=df["sell_trade_count"], name="Số lệnh Bán", orientation="h", marker_color=COLOR_SELL,
            hovertemplate="Giá %{y:,.2f}k<br>Lệnh Bán: %{x:,.0f}<extra></extra>",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(
            y=y, x=df["avg_buy_order_tr"], mode="lines+markers", name="TB/lệnh Mua (tr)",
            line=dict(color=COLOR_BUY, width=2), marker=dict(size=6),
            hovertemplate="Giá %{y:,.2f}k<br>TB Mua: %{x:,.1f} tr/lệnh<extra></extra>",
        ),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(
            y=y, x=df["avg_sell_order_tr"], mode="lines+markers", name="TB/lệnh Bán (tr)",
            line=dict(color=COLOR_SELL, width=2), marker=dict(size=6),
            hovertemplate="Giá %{y:,.2f}k<br>TB Bán: %{x:,.1f} tr/lệnh<extra></extra>",
        ),
        row=1, col=2,
    )

    fig.update_layout(barmode="stack")
    _apply_base_layout(fig, height=max(440, min(680, len(df) * 18 + 160)), margin=dict(l=58, r=26, t=54, b=40))
    fig.update_yaxes(title_text="Mức giá (1,000 VNĐ)", row=1, col=1)
    fig.update_xaxes(title_text="Số lệnh khớp", row=1, col=1)
    fig.update_xaxes(title_text="Triệu VNĐ / lệnh", row=1, col=2)
    return fig


def plot_session_buy_sell_breakdown(
    breakdown_df: pd.DataFrame,
    symbol: str,
    metric_mode: str = "value",
) -> go.Figure:
    """Grouped bar chart comparing Buy vs Sell + Net line across sessions in the selected period."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    if breakdown_df.empty:
        return _apply_base_layout(fig, height=340, title=f"Chưa có dữ liệu từng phiên cho {symbol}")

    if metric_mode == "orders":
        b_col, s_col, n_col = "buy_trade_count", "sell_trade_count", "net_orders"
        y_lbl, unit_lbl, fmt = "Số lệnh", "lệnh", ",.0f"
        title = f"Tổng hợp Số lượng Lệnh Mua/Bán theo từng Phiên — {symbol}"
    elif metric_mode == "volume":
        b_col, s_col, n_col = "buy_volume", "sell_volume", "net_volume"
        y_lbl, unit_lbl, fmt = "Khối lượng (cp)", "cp", ",.0f"
        title = f"Tổng hợp Khối lượng Mua/Bán theo từng Phiên — {symbol}"
    else:
        b_col, s_col, n_col = "buy_value_bn", "sell_value_bn", "net_value_bn"
        y_lbl, unit_lbl, fmt = "Giá trị (tỷ VNĐ)", "tỷ", ",.2f"
        title = f"Tổng hợp Số tiền Mua/Bán theo từng Phiên — {symbol} (tỷ VNĐ)"

    x = breakdown_df["trade_date"]
    fig.add_trace(
        go.Bar(
            x=x, y=breakdown_df[b_col], name="Bên MUA", marker_color=COLOR_BUY,
            hovertemplate=f"Ngày %{{x}}<br>Mua: %{{y:{fmt}}} {unit_lbl}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=x, y=breakdown_df[s_col], name="Bên BÁN", marker_color=COLOR_SELL,
            hovertemplate=f"Ngày %{{x}}<br>Bán: %{{y:{fmt}}} {unit_lbl}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x, y=breakdown_df[n_col], mode="lines+markers", name="Ròng (Mua − Bán)",
            line=dict(color=COLOR_CYAN, width=2.4), marker=dict(size=7),
            hovertemplate=f"Ngày %{{x}}<br>Ròng: %{{y:+{fmt}}} {unit_lbl}<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_hline(y=0, line_color="rgba(148,163,184,0.35)", line_dash="dot", line_width=1, secondary_y=True)
    fig.update_layout(barmode="group")
    _apply_base_layout(fig, height=360, title=title)
    fig.update_xaxes(type="category", title_text="Ngày giao dịch")
    fig.update_yaxes(title_text=y_lbl, secondary_y=False)
    fig.update_yaxes(title_text=f"Ròng ({unit_lbl})", showgrid=False, secondary_y=True)
    return fig


def plot_symbol_period_liquidity(hist_df: pd.DataFrame, symbol: str, period_label: str = "Ngày") -> go.Figure:
    """OHLCV-based historical liquidity by Day/Week/Month (estimated traded value in tỷ VNĐ)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.70, 0.30],
        specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
    )
    if hist_df.empty:
        return _apply_base_layout(fig, height=400, title=f"Chưa có dữ liệu lịch sử {symbol}")

    bar_colors = [
        COLOR_BUY if up else COLOR_SELL
        for up in hist_df["up_period"]
    ]
    ma_w = int(hist_df["ma_window"].iloc[0]) if "ma_window" in hist_df.columns else 20

    fig.add_trace(
        go.Bar(
            x=hist_df["label"],
            y=hist_df["est_value_bn"],
            name=f"GTGD ước tính ({period_label})",
            marker_color=bar_colors,
            opacity=0.68,
            hovertemplate="Kỳ: %{x}<br>GTGD ước tính: %{y:,.1f} tỷ VNĐ<extra></extra>",
        ),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hist_df["label"],
            y=hist_df["val_ma"],
            mode="lines",
            name=f"TB {ma_w} {period_label.lower()}",
            line=dict(color=COLOR_AMBER, width=2),
        ),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hist_df["label"],
            y=hist_df["close"],
            mode="lines+markers",
            marker=dict(size=4),
            name="Giá đóng cửa (k)",
            line=dict(color=COLOR_CYAN, width=2.2),
            hovertemplate="Kỳ: %{x}<br>Giá: %{y:,.2f}k<extra></extra>",
        ),
        row=1, col=1, secondary_y=True,
    )

    rv = hist_df["val_ratio_ma"].fillna(0)
    rv_colors = [COLOR_AMBER if v >= 1.3 else (COLOR_BUY if v >= 1.0 else COLOR_NEUTRAL) for v in rv]
    fig.add_trace(
        go.Bar(
            x=hist_df["label"],
            y=rv,
            name="Hệ số / TB",
            marker_color=rv_colors,
            hovertemplate="Kỳ: %{x}<br>Hệ số/TB: %{y:.2f}x<extra></extra>",
        ),
        row=2, col=1,
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="rgba(226,232,240,0.4)", line_width=1, row=2, col=1)
    fig.add_hline(y=1.3, line_dash="dot", line_color=COLOR_AMBER, line_width=1.2, row=2, col=1)

    _apply_base_layout(fig, height=440, title=f"{symbol} — Lịch sử Thanh khoản theo {period_label} (Ước tính OHLCV, tỷ VNĐ)")
    fig.update_xaxes(type="category", nticks=18, row=2, col=1)
    fig.update_yaxes(title_text="GTGD (tỷ VNĐ)", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Giá (k)", showgrid=False, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text="GTGD / TB", row=2, col=1)
    return fig


def plot_cvd_and_vwap(flow_df: pd.DataFrame, whale_df: pd.DataFrame, symbol: str, show_whales: bool = True) -> go.Figure:
    """Intraday Price + VWAP + Whale markers (top) and Volume Delta + CVD (bottom)."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.55, 0.45],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    fig.add_trace(
        go.Scatter(
            x=flow_df["time"],
            y=flow_df["price_close"],
            mode="lines+markers",
            marker=dict(size=4),
            name="Giá khớp",
            line=dict(color="#f8fafc", width=2),
            hovertemplate="%{x|%H:%M}<br>Giá: %{y:,.2f}k<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=flow_df["time"],
            y=flow_df["vwap"],
            mode="lines",
            name="VWAP",
            line=dict(color=COLOR_PURPLE, width=1.8, dash="dash"),
            hovertemplate="%{x|%H:%M}<br>VWAP: %{y:,.2f}k<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if show_whales and whale_df is not None and not whale_df.empty:
        w_plot = whale_df.head(120)
        for cat, label, color, sym_m in [
            ("buy", "Lệnh lớn MUA", COLOR_BUY, "triangle-up"),
            ("sell", "Lệnh lớn BÁN", COLOR_SELL, "triangle-down"),
        ]:
            sub = w_plot[w_plot["cat"] == cat]
            if not sub.empty:
                sz = np.clip(np.sqrt(sub["volume"]) * 0.25, 8, 22)
                fig.add_trace(
                    go.Scatter(
                        x=sub["time"],
                        y=sub["price"],
                        mode="markers",
                        name=label,
                        marker=dict(color=color, size=sz, symbol=sym_m, opacity=0.85, line=dict(color="#0b0f17", width=0.8)),
                        customdata=sub["volume"],
                        hovertemplate="%{x|%H:%M:%S}<br>Giá: %{y:,.2f}k<br>KL: %{customdata:,.0f}<extra>" + label + "</extra>",
                    ),
                    row=1,
                    col=1,
                )

    d_colors = [COLOR_BUY if d >= 0 else COLOR_SELL for d in flow_df["delta"]]
    fig.add_trace(
        go.Bar(
            x=flow_df["time"],
            y=flow_df["delta"],
            name="Delta từng nến",
            marker_color=d_colors,
            opacity=0.65,
            hovertemplate="%{x|%H:%M}<br>Delta: %{y:+,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=flow_df["time"],
            y=flow_df["cum_delta"],
            mode="lines",
            name="CVD (Delta lũy kế)",
            line=dict(color=COLOR_CYAN, width=2.4),
            hovertemplate="%{x|%H:%M}<br>CVD: %{y:+,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    _apply_base_layout(fig, height=500, title=f"Dòng tiền Chủ động Trong phiên: Giá, VWAP & CVD — {symbol}")
    fig.update_yaxes(title_text="Giá (1k VNĐ)", row=1, col=1)
    fig.update_yaxes(title_text="Delta nến", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="CVD lũy kế", showgrid=False, row=2, col=1, secondary_y=True)
    return fig


def plot_multisession_depth_heatmap(
    multi_df: pd.DataFrame,
    poc_df: pd.DataFrame,
    symbol: str,
    metric: str = "total_volume",
) -> go.Figure:
    """Price × Date liquidity heatmap with POC migration overlay."""
    pivot = multi_df.pivot_table(
        index="price",
        columns="trade_date",
        values=metric,
        aggfunc="sum",
        fill_value=0.0,
    ).sort_index(ascending=True)

    if metric == "delta":
        lim = max(float(np.abs(pivot.values).max()), 1.0)
        colorscale = [[0.0, "#ff4d6d"], [0.5, "#1e293b"], [1.0, "#00d084"]]
        title = f"Heatmap Delta Chủ động Đa phiên — {symbol} (Xanh = Cầu thắng, Đỏ = Cung thắng)"
        zmin, zmax, zmid = -lim, lim, 0.0
        cb_title = "Delta"
    else:
        colorscale = [[0.0, "#0f172a"], [0.25, "#1d4ed8"], [0.55, "#06b6d4"], [0.80, "#f59e0b"], [1.0, "#fef08a"]]
        title = f"Heatmap Mật độ Khối lượng Đa phiên — {symbol} (Kèm đường dịch chuyển POC)"
        zmin, zmax, zmid = 0.0, None, None
        cb_title = "KL khớp"

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=list(pivot.columns),
            y=list(pivot.index),
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            zmid=zmid,
            colorbar=dict(title=dict(text=cb_title, font=dict(color=TEXT_COLOR)), thickness=14),
            hovertemplate="Ngày: %{x}<br>Giá: %{y:,.2f}k<br>Giá trị: %{z:,.0f}<extra></extra>",
        )
    )

    if not poc_df.empty:
        fig.add_trace(
            go.Scatter(
                x=poc_df["trade_date"],
                y=poc_df["poc_price"],
                mode="lines+markers",
                name="Đường POC",
                line=dict(color="#f8fafc", width=2.2),
                marker=dict(size=8, color=COLOR_AMBER, line=dict(color="#0b0f17", width=1.2)),
                hovertemplate="Ngày: %{x}<br>POC: %{y:,.2f}k<extra></extra>",
            )
        )

    _apply_base_layout(fig, height=520, title=title)
    fig.update_xaxes(title_text="Ngày giao dịch", type="category")
    fig.update_yaxes(title_text="Mức giá (1,000 VNĐ)")
    return fig
