"""
Standalone Streamlit Dashboard: Độ Sâu Thanh Khoản Cổ Phiếu & Thị Trường Chung.
Chạy bằng lệnh:
    streamlit run liquidity_app.py
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from liquidity.charts import (
    plot_cvd_and_vwap,
    plot_imbalance_vs_change_scatter,
    plot_index_liquidity_history,
    plot_intraday_volume_pacing,
    plot_market_breadth_liquidity,
    plot_multisession_depth_heatmap,
    plot_order_count_profile,
    plot_orderbook_depth_curve,
    plot_orderbook_dom_ladder,
    plot_orderbook_imbalance_bars,
    plot_sector_liquidity_treemap,
    plot_session_buy_sell_breakdown,
    plot_symbol_period_liquidity,
    plot_top_liquidity_bars,
    plot_two_sided_liquidity_depth,
    plot_volume_profile_advanced,
)
from liquidity.data import (
    INDEX_OPTIONS,
    MARKET_GROUPS,
    batch_sync_profiles_to_mysql,
    build_orderbook_ladder,
    check_mysql_status,
    compute_market_breadth_from_board,
    compute_volume_profile_metrics,
    fetch_index_intraday_pacing,
    fetch_index_liquidity_history,
    fetch_price_board_snapshot,
    fetch_symbol_intraday_raw,
    fetch_symbol_period_liquidity_history,
    get_available_periods_mysql,
    get_default_mysql_config,
    list_saved_sessions_mysql,
    load_multisession_depth_from_mysql,
    load_period_price_depth,
    save_profile_to_mysql,
)
from liquidity.price_step_panel import (
    build_panel_payload,
    render_money_flow_profile_html,
    render_price_step_panels_html,
)

# ---------------------------------------------------------------------------
# Page config & Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VN Market Liquidity & Depth Terminal",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp {
        background-color: #0b0f17;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f1522;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
        font-size: 12px !important;
    }
    div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
        font-size: 22px !important;
        font-weight: 700 !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(30, 41, 59, 0.45);
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        color: #cbd5e1;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(56, 189, 248, 0.18) !important;
        color: #38bdf8 !important;
        border-bottom: 2px solid #38bdf8 !important;
    }
    .status-pill-ok {
        display: inline-block;
        background: rgba(0, 208, 132, 0.15);
        color: #00d084;
        border: 1px solid rgba(0, 208, 132, 0.4);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 12px;
        font-weight: 600;
    }
    .status-pill-off {
        display: inline-block;
        background: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.4);
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 12px;
        font-weight: 600;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("🌊 Liquidity Terminal")
st.sidebar.caption("Độ sâu Thanh khoản • Sổ lệnh • Volume Profile")

group_names = list(MARKET_GROUPS.keys()) + ["Tự chọn"]
selected_group = st.sidebar.selectbox("Rổ cổ phiếu phân tích", group_names, index=0)

all_known_syms = MARKET_GROUPS["Toàn rổ thanh khoản (~65 mã)"]
if selected_group == "Tự chọn":
    selected_tickers = st.sidebar.multiselect(
        "Chọn các mã cổ phiếu",
        options=sorted(all_known_syms),
        default=["FPT", "HPG", "VCB", "SSI", "VHM", "MWG", "TCB", "MBB"],
    )
    extra_input = st.sidebar.text_input("Thêm mã khác (cách nhau dấu phẩy)", value="")
    if extra_input.strip():
        extras = [x.strip().upper() for x in extra_input.split(",") if x.strip()]
        selected_tickers = list(dict.fromkeys(selected_tickers + extras))
else:
    selected_tickers = MARKET_GROUPS[selected_group]
    st.sidebar.caption(f"Đã chọn **{len(selected_tickers)}** mã thuộc nhóm **{selected_group}**.")

st.sidebar.markdown("---")
st.sidebar.subheader("📈 Thị Trường Chung")
index_symbol = st.sidebar.selectbox(
    "Chỉ số theo dõi",
    options=list(INDEX_OPTIONS.keys()),
    format_func=lambda k: f"{k} — {INDEX_OPTIONS[k]}",
    index=0,
)
lookback_label = st.sidebar.selectbox(
    "Khung lịch sử chỉ số",
    ["3 Tháng", "6 Tháng", "1 Năm", "2 Năm"],
    index=1,
)
lookback_days = {"3 Tháng": 90, "6 Tháng": 180, "1 Năm": 365, "2 Năm": 730}[lookback_label]
pacing_sessions = st.sidebar.slider("Số phiên so sánh tốc độ khớp (Pacing)", 3, 20, 10)

st.sidebar.markdown("---")
with st.sidebar.expander("🗄️ Cấu hình MySQL (Tùy chọn)", expanded=False):
    def_cfg = get_default_mysql_config()
    m_host = st.text_input("Host", value=def_cfg.get("host", "localhost"), key="liq_m_host")
    m_port = st.number_input("Port", value=int(def_cfg.get("port", 3306)), step=1, key="liq_m_port")
    m_user = st.text_input("User", value=def_cfg.get("user", "root"), key="liq_m_user")
    m_pass = st.text_input("Password", value=def_cfg.get("password", ""), type="password", key="liq_m_pass")
    m_db = st.text_input("Database", value=def_cfg.get("database", "vnstock_db"), key="liq_m_db")
    auto_save_mysql = st.checkbox("Tự động lưu Volume Profile vào MySQL", value=False)
    check_db_btn = st.button("🔌 Kiểm tra kết nối MySQL", width="stretch")

mysql_config = {
    "host": m_host,
    "port": int(m_port),
    "user": m_user,
    "password": m_pass,
    "database": m_db,
}

if "mysql_ok" not in st.session_state:
    st.session_state["mysql_ok"] = False
    st.session_state["mysql_msg"] = "Chưa kiểm tra (chế độ Live mặc định)"

if check_db_btn:
    ok, msg = check_mysql_status(mysql_config)
    st.session_state["mysql_ok"] = ok
    st.session_state["mysql_msg"] = msg

if st.session_state["mysql_ok"]:
    st.sidebar.markdown('<span class="status-pill-ok">● MySQL Sẵn sàng</span>', unsafe_allow_html=True)
else:
    st.sidebar.markdown('<span class="status-pill-off">○ Live Mode (MySQL chưa bật)</span>', unsafe_allow_html=True)

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Làm mới dữ liệu Live", type="primary", width="stretch"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.caption(f"Cập nhật lúc: {datetime.now().strftime('%H:%M:%S • %d/%m/%Y')}")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🌊 Độ Sâu Thanh Khoản Cổ Phiếu & Thị Trường Chung")
st.caption(
    f"Nguồn dữ liệu: **vnstock (VCI)** + MySQL tùy chọn (fallback mượt) • "
    f"Chỉ số: **{index_symbol}** • Rổ theo dõi: **{selected_group} ({len(selected_tickers)} mã)**"
)

if not selected_tickers:
    st.warning("Vui lòng chọn ít nhất 1 mã cổ phiếu ở thanh bên trái.")
    st.stop()

# Fetch live price board snapshot once per render (cached 60s)
with st.spinner(f"Đang tải bảng giá & sổ lệnh cho {len(selected_tickers)} mã..."):
    board_df, board_err = fetch_price_board_snapshot(tuple(selected_tickers))

if board_err and board_df.empty:
    st.warning(f"⚠️ {board_err}")

breadth, sector_df = compute_market_breadth_from_board(board_df) if not board_df.empty else ({}, pd.DataFrame())


# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_mkt, tab_ob, tab_step, tab_vp, tab_heat, tab_scan = st.tabs(
    [
        "🌐 Thị Trường Chung",
        "📚 Độ Sâu Sổ Lệnh",
        "📌 Bước Giá (Phiên / Tuần / Tháng)",
        "📊 Volume Profile & Dòng Tiền",
        "🔥 Heatmap Đa Phiên",
        "🔎 Screener & Ma Trận",
    ]
)


# ===========================================================================
# TAB 1: MARKET-WIDE LIQUIDITY DEPTH
# ===========================================================================
with tab_mkt:
    # KPI strip from live basket
    if breadth:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Tổng GTGD rổ theo dõi",
            f"{breadth['total_value_bn']:,.1f} tỷ",
            f"KL: {breadth['total_volume']/1e6:,.1f} tr cp",
        )
        k2.metric(
            "Độ rộng (Tăng / Giảm)",
            f"{breadth['advancers']} / {breadth['decliners']}",
            f"Trần {breadth['ceilings']} • Sàn {breadth['floors']}",
        )
        adv_ratio = (
            breadth["value_advancers_bn"] / breadth["total_value_bn"] * 100.0
            if breadth["total_value_bn"] > 0
            else 0.0
        )
        k3.metric(
            "Dòng tiền vào mã Tăng",
            f"{breadth['value_advancers_bn']:,.0f} tỷ",
            f"{adv_ratio:.1f}% tổng GTGD",
        )
        k4.metric(
            "Khối ngoại ròng (rổ)",
            f"{breadth['foreign_net_bn']:+,.1f} tỷ",
        )
        obi_pct = breadth["market_obi"] * 100.0
        k5.metric(
            "OBI Sổ lệnh toàn rổ",
            f"{obi_pct:+.1f}%",
            "Thiên Mua" if obi_pct > 5 else ("Thiên Bán" if obi_pct < -5 else "Cân bằng"),
        )
        st.markdown("---")

    # Index history liquidity chart
    idx_hist, idx_err = fetch_index_liquidity_history(index_symbol, days=lookback_days)
    if not idx_hist.empty:
        last_idx = idx_hist.iloc[-1]
        c_i1, c_i2, c_i3, c_i4 = st.columns(4)
        c_i1.metric(
            f"Điểm {index_symbol}",
            f"{last_idx['close']:,.2f}",
            f"{last_idx.get('change_pct', 0):+.2f}%",
        )
        c_i2.metric("KL phiên gần nhất", f"{last_idx['volume']:,.0f}")
        c_i3.metric("Hệ số KL / MA20", f"{last_idx.get('vol_ratio_ma20', 1):.2f}x")
        c_i4.metric(
            "Phân vị Thanh khoản (120P)",
            f"{last_idx.get('vol_pct_rank', 50):.0f}%",
            "Đột biến cao" if last_idx.get("vol_pct_rank", 50) >= 80 else ("Thấp" if last_idx.get("vol_pct_rank", 50) <= 25 else "Bình thường"),
        )
        st.plotly_chart(plot_index_liquidity_history(idx_hist, index_symbol), width="stretch")
    else:
        st.info(f"ℹ️ {idx_err or 'Chưa tải được dữ liệu lịch sử chỉ số.'}")

    # Intraday pacing + Liquidity-weighted breadth
    col_pace, col_br = st.columns([3, 2])
    with col_pace:
        pacing_df, pacing_meta, pacing_err = fetch_index_intraday_pacing(
            index_symbol, lookback_days=pacing_sessions, interval="5m"
        )
        if not pacing_df.empty:
            st.plotly_chart(plot_intraday_volume_pacing(pacing_df, pacing_meta, index_symbol), width="stretch")
            if pd.notna(pacing_meta.get("pacing_ratio")):
                pr = pacing_meta["pacing_ratio"]
                proj = pacing_meta.get("projected_eod_vol")
                st.caption(
                    f"⏱️ Tại **{pacing_meta.get('latest_hm')} ({pacing_meta.get('latest_date')})**: "
                    f"Tốc độ khớp lệnh đạt **{pr:.2f}x** ({(pr-1)*100:+.1f}%) so với TB "
                    f"{pacing_meta.get('sessions_compared')} phiên trước."
                    + (f" Ước tính KL cuối phiên: **~{proj:,.0f}** cp." if pd.notna(proj) else "")
                )
        else:
            st.info(f"ℹ️ {pacing_err or 'Chưa có dữ liệu tốc độ khớp lệnh intraday cho chỉ số.'}")

    with col_br:
        if breadth:
            st.markdown("##### Độ rộng Thị trường: Số lượng vs Dòng tiền")
            st.plotly_chart(plot_market_breadth_liquidity(breadth), width="stretch")
            if not sector_df.empty:
                st.markdown("##### Tóm tắt Thanh khoản theo Ngành")
                st.dataframe(
                    sector_df[["sector", "count", "total_value_bn", "weighted_change_pct", "foreign_net_bn", "obi"]]
                    .rename(
                        columns={
                            "sector": "Ngành",
                            "count": "Số mã",
                            "total_value_bn": "GTGD (tỷ)",
                            "weighted_change_pct": "Biến động (%)",
                            "foreign_net_bn": "NN ròng (tỷ)",
                            "obi": "OBI",
                        }
                    )
                    .style.format(
                        {
                            "GTGD (tỷ)": "{:,.1f}",
                            "Biến động (%)": "{:+.2f}%",
                            "NN ròng (tỷ)": "{:+,.1f}",
                            "OBI": "{:+.2f}",
                        }
                    ),
                    width="stretch",
                    height=210,
                )

    # Sector liquidity treemap & Top movers
    if not board_df.empty:
        st.markdown("---")
        tm_color = st.radio(
            "Chỉ số tô màu Treemap:",
            options=["change_pct", "orderbook_imbalance", "foreign_net_value_bn"],
            format_func=lambda k: {
                "change_pct": "% Thay đổi giá",
                "orderbook_imbalance": "Mất cân bằng Sổ lệnh (OBI)",
                "foreign_net_value_bn": "Dòng tiền Khối ngoại ròng",
            }[k],
            horizontal=True,
        )
        st.plotly_chart(plot_sector_liquidity_treemap(board_df, color_metric=tm_color), width="stretch")

        c_top1, c_top2 = st.columns(2)
        with c_top1:
            st.plotly_chart(plot_top_liquidity_bars(board_df, top_n=12, metric="accumulated_value_bn"), width="stretch")
        with c_top2:
            bar_mode = st.selectbox(
                "Bảng xếp hạng bên phải:",
                ["foreign_net_value_bn", "rel_vol_2w"],
                format_func=lambda k: "Khối ngoại Mua/Bán ròng" if k == "foreign_net_value_bn" else "Đột biến KL (vs TB 2 tuần)",
                label_visibility="collapsed",
            )
            st.plotly_chart(plot_top_liquidity_bars(board_df, top_n=12, metric=bar_mode), width="stretch")


# ===========================================================================
# TAB 2: ORDERBOOK DEPTH (SỔ LỆNH BID/ASK)
# ===========================================================================
with tab_ob:
    st.subheader("📚 Độ Sâu Sổ Lệnh Trực Tiếp (Bid / Ask Depth & DOM Ladder)")
    st.caption("Dữ liệu 3 bước giá (hoặc nhiều hơn nếu sàn trả về) từ bảng giá VCI — thể hiện tường mua/bán, spread và mức độ mất cân bằng cung cầu.")

    c_ob_sel, c_ob_custom = st.columns([2, 2])
    with c_ob_sel:
        ob_sym_list = list(board_df["symbol"].unique()) if not board_df.empty else selected_tickers
        ob_sym = st.selectbox("Chọn mã xem độ sâu sổ lệnh:", ob_sym_list, index=0, key="ob_sym_select")
    with c_ob_custom:
        ob_custom = st.text_input("Hoặc nhập mã bất kỳ (Enter):", value="", key="ob_sym_custom").strip().upper()

    target_ob_sym = ob_custom if ob_custom else ob_sym
    row_df = board_df[board_df["symbol"] == target_ob_sym] if not board_df.empty else pd.DataFrame()
    if row_df.empty and target_ob_sym:
        single_df, s_err = fetch_price_board_snapshot((target_ob_sym,))
        if not single_df.empty:
            row_df = single_df
        elif s_err:
            st.warning(s_err)

    if not row_df.empty:
        r = row_df.iloc[0]
        ladder_df = build_orderbook_ladder(r)

        o1, o2, o3, o4, o5, o6 = st.columns(6)
        o1.metric("Giá khớp", f"{r['match_price']:,.2f}k", f"{r['change_pct']:+.2f}%")
        o2.metric("Tổng KL Đặt MUA", f"{r['total_bid_vol']:,.0f}")
        o3.metric("Tổng KL Đặt BÁN", f"{r['total_ask_vol']:,.0f}")
        ba_str = "∞" if np.isinf(r["bid_ask_ratio"]) else f"{r['bid_ask_ratio']:.2f}x"
        o4.metric("Tỷ lệ Bid / Ask", ba_str, f"OBI {r['orderbook_imbalance']*100:+.1f}%")
        o5.metric(
            "Spread (Bid1–Ask1)",
            f"{r['spread_abs']:.2f}k" if pd.notna(r["spread_abs"]) else "N/A",
            f"{r['spread_bps']:.1f} bps" if pd.notna(r["spread_bps"]) else "",
        )
        o6.metric("GTGD phiên", f"{r['accumulated_value_bn']:,.1f} tỷ", f"NN {r['foreign_net_value_bn']:+,.1f} tỷ")

        col_dc, col_dom = st.columns(2)
        with col_dc:
            st.plotly_chart(
                plot_orderbook_depth_curve(ladder_df, target_ob_sym, match_price=float(r["match_price"])),
                width="stretch",
            )
        with col_dom:
            st.plotly_chart(plot_orderbook_dom_ladder(ladder_df, target_ob_sym), width="stretch")

        if not ladder_df.empty:
            st.markdown(f"##### Chi tiết từng bước giá — {target_ob_sym}")
            bids_t = ladder_df[ladder_df["side"] == "BID"].sort_values("level").reset_index(drop=True)
            asks_t = ladder_df[ladder_df["side"] == "ASK"].sort_values("level").reset_index(drop=True)
            max_len = max(len(bids_t), len(asks_t))
            comb_rows = []
            for i in range(max_len):
                comb_rows.append(
                    {
                        "KL Bid Lũy kế": bids_t.loc[i, "cum_volume"] if i < len(bids_t) else np.nan,
                        "KL Bid": bids_t.loc[i, "volume"] if i < len(bids_t) else np.nan,
                        "Giá Bid (k)": bids_t.loc[i, "price"] if i < len(bids_t) else np.nan,
                        "Bước": f"Mức {i+1}",
                        "Giá Ask (k)": asks_t.loc[i, "price"] if i < len(asks_t) else np.nan,
                        "KL Ask": asks_t.loc[i, "volume"] if i < len(asks_t) else np.nan,
                        "KL Ask Lũy kế": asks_t.loc[i, "cum_volume"] if i < len(asks_t) else np.nan,
                    }
                )
            st.dataframe(
                pd.DataFrame(comb_rows).style.format(
                    {
                        "KL Bid Lũy kế": "{:,.0f}",
                        "KL Bid": "{:,.0f}",
                        "Giá Bid (k)": "{:,.2f}",
                        "Giá Ask (k)": "{:,.2f}",
                        "KL Ask": "{:,.0f}",
                        "KL Ask Lũy kế": "{:,.0f}",
                    },
                    na_rep="—",
                ),
                width="stretch",
                hide_index=True,
            )
    else:
        st.info("Chưa có dữ liệu sổ lệnh cho mã được chọn.")

    if not board_df.empty:
        st.markdown("---")
        st.plotly_chart(plot_orderbook_imbalance_bars(board_df, top_n=28), width="stretch")


# ===========================================================================
# TAB 2B: FIREANT-STYLE PRICE STEP DISTRIBUTION (PHIÊN / TUẦN / THÁNG)
# ===========================================================================
with tab_step:
    st.subheader("📌 Khớp Lệnh Theo Bước Giá — Phiên / Tuần / Tháng")
    st.caption(
        "Bảng thống kê Mua / Bán / Không xác định theo từng mức giá cho từng mã cổ phiếu. "
        "Nhấn **Giá** hoặc **Tổng** để sắp xếp, đổi **10/15/20/30/Tất cả**, chuyển nhanh **KL / GT / Lệnh** và rê chuột vào từng dòng để xem chi tiết."
    )

    sc1, sc2, sc3, sc4, sc5 = st.columns([1.8, 1.4, 1.8, 1.2, 1.2])
    with sc1:
        ps_sym_pick = st.selectbox("Chọn mã cổ phiếu:", selected_tickers, index=0, key="ps_sym_select")
        ps_sym_custom = st.text_input("Hoặc nhập mã bất kỳ:", value="", key="ps_sym_custom").strip().upper()
        ps_symbol = ps_sym_custom if ps_sym_custom else ps_sym_pick
    with sc2:
        ps_layout = st.radio(
            "Chế độ hiển thị:",
            ["Biểu đồ Dòng Tiền (POC/VA)", "3 bảng gọn", "1 bảng chi tiết"],
            index=0,
            key="ps_layout",
        )
    with sc3:
        ps_source = st.radio(
            "Nguồn dữ liệu:",
            ["Kết hợp Live + MySQL", "Chỉ đọc MySQL"],
            index=0,
            key="ps_source",
        )
    with sc4:
        ps_bin_step = st.selectbox(
            "Gộp bước giá (k)",
            [0.0, 0.05, 0.1, 0.2, 0.5, 1.0],
            format_func=lambda x: "Nguyên bản" if x == 0.0 else f"{x:.2f}k",
            index=0,
            key="ps_bin_step",
        )
    with sc5:
        ps_top_n = st.selectbox(
            "Số dòng mặc định",
            [10, 15, 20, 30, 0],
            format_func=lambda x: "Tất cả" if x == 0 else str(x),
            index=0,
            key="ps_top_n",
        )

    # Resolve reference, ceiling, floor prices for VN color coding
    ps_ref_session, ps_ceil_session, ps_floor_session = 0.0, 0.0, 0.0
    ps_board_row = board_df[board_df["symbol"] == ps_symbol] if not board_df.empty else pd.DataFrame()
    if ps_board_row.empty and ps_symbol:
        ps_single_df, _ = fetch_price_board_snapshot((ps_symbol,))
        if not ps_single_df.empty:
            ps_board_row = ps_single_df
    if not ps_board_row.empty:
        _br = ps_board_row.iloc[0]
        ps_ref_session = float(_br["ref_price"]) if pd.notna(_br.get("ref_price")) else 0.0
        ps_ceil_session = float(_br["ceiling"]) if pd.notna(_br.get("ceiling")) else 0.0
        ps_floor_session = float(_br["floor"]) if pd.notna(_br.get("floor")) else 0.0

    # Date anchors (current week Mon-Sun & current month 1st-end)
    ps_today = date.today()
    ps_cur_iso_year, ps_cur_iso_week, _ = ps_today.isocalendar()
    ps_cur_week_str = f"{ps_cur_iso_year}-W{ps_cur_iso_week:02d}"
    ps_cur_month_str = ps_today.strftime("%Y-%m")
    ps_avail = get_available_periods_mysql(ps_symbol, mysql_config)

    # Action bar + optional period selector when viewing 1 detail card
    ps_action_col1, ps_action_col2 = st.columns([1.4, 3.6])
    with ps_action_col1:
        ps_save_btn = st.button("💾 Lưu phiên Live → MySQL", key="ps_save_live_btn", width="stretch")

    # Fetch live intraday raw ticks once
    ps_live_raw = pd.DataFrame()
    ps_live_err = None
    if ps_source == "Kết hợp Live + MySQL":
        with st.spinner(f"Đang tải khớp lệnh bước giá {ps_symbol}..."):
            ps_live_raw, ps_live_err = fetch_symbol_intraday_raw(ps_symbol, page_size=15000)

    if ps_save_btn:
        if not ps_live_raw.empty:
            p_sv, _, _, s_sv = compute_volume_profile_metrics(ps_live_raw, bin_step=0.0, latest_session_only=True)
            if not p_sv.empty and s_sv.get("trade_date"):
                ok_sv, msg_sv = save_profile_to_mysql(ps_symbol, s_sv["trade_date"], p_sv, ps_live_raw, mysql_config)
                if ok_sv:
                    st.success(f"✅ {msg_sv}")
                    st.session_state["mysql_ok"] = True
                else:
                    st.error(f"❌ {msg_sv}")
            else:
                st.warning("Dữ liệu phiên hiện tại chưa đủ để lưu.")
        else:
            st.warning("Chưa có dữ liệu Live intraday để lưu vào MySQL.")

    # Lookup historical daily close right before week/month start as reference price
    ps_hist_daily, _ = fetch_symbol_period_liquidity_history(ps_symbol, period_type="1D", days=65)

    def _get_period_ref_price(start_dt: date, fallback: float) -> float:
        if ps_hist_daily is not None and not ps_hist_daily.empty:
            prev = ps_hist_daily[ps_hist_daily["period_key"].dt.date < start_dt]
            if not prev.empty:
                val = float(prev.iloc[-1]["close"])
                if val > 0:
                    return val
        return fallback

    def _build_panel_for_period(label: str, start_dt: date, end_dt: date, is_session: bool = False) -> dict:
        if is_session:
            if ps_source == "Kết hợp Live + MySQL" and not ps_live_raw.empty:
                p_df, _, _, summ = compute_volume_profile_metrics(
                    ps_live_raw,
                    bin_step=ps_bin_step,
                    value_area_pct=0.70,
                    latest_session_only=True,
                )
                d_lbl = str(summ.get("trade_date", ""))
                return build_panel_payload(
                    p_df,
                    summ,
                    symbol=ps_symbol,
                    period_label=label,
                    date_label=d_lbl,
                    ref_price=ps_ref_session,
                    ceiling=ps_ceil_session,
                    floor=ps_floor_session,
                    source_note="Live vnstock",
                    default_top_n=ps_top_n,
                )
            p_df, _, _, summ, _, note = load_period_price_depth(
                ps_symbol,
                str(start_dt),
                str(end_dt),
                mysql_config,
                live_raw_df=None,
                bin_step=ps_bin_step,
            )
            return build_panel_payload(
                p_df,
                summ,
                symbol=ps_symbol,
                period_label=label,
                date_label=str(start_dt),
                ref_price=ps_ref_session,
                ceiling=ps_ceil_session,
                floor=ps_floor_session,
                source_note="MySQL" if not p_df.empty else "",
                warning_note="" if not p_df.empty else (ps_live_err or note),
                default_top_n=ps_top_n,
            )

        # Week / Month / Custom range
        lv_arg = ps_live_raw if (ps_source == "Kết hợp Live + MySQL" and not ps_live_raw.empty) else None
        p_df, _, _, summ, _, note = load_period_price_depth(
            ps_symbol,
            str(start_dt),
            str(end_dt),
            mysql_config,
            live_raw_df=lv_arg,
            bin_step=ps_bin_step,
        )
        n_sess = int(summ.get("sessions_included", 0)) if summ else 0
        ref_p = _get_period_ref_price(start_dt, ps_ref_session)
        d_range = f"{start_dt.strftime('%d/%m')}–{end_dt.strftime('%d/%m')}"
        if p_df.empty:
            return build_panel_payload(
                p_df,
                summ,
                symbol=ps_symbol,
                period_label=label,
                date_label=d_range,
                ref_price=ref_p,
                warning_note=note,
                default_top_n=ps_top_n,
            )
        src_note = f"{n_sess} phiên"
        warn_note = ""
        if n_sess <= 1:
            warn_note = "Mới có 1 phiên — lưu MySQL mỗi ngày để gộp đủ"
        elif summ.get("order_count_source") != "exact":
            warn_note = "Một số phiên cũ chưa tách số lệnh M/B"
        return build_panel_payload(
            p_df,
            summ,
            symbol=ps_symbol,
            period_label=label,
            date_label=summ.get("date_range_label", d_range),
            ref_price=ref_p,
            source_note=src_note,
            warning_note=warn_note,
            default_top_n=ps_top_n,
        )

    def _week_bounds(iso_week_str: str) -> tuple[date, date]:
        y_s, w_s = iso_week_str.split("-W")
        return date.fromisocalendar(int(y_s), int(w_s), 1), date.fromisocalendar(int(y_s), int(w_s), 7)

    def _month_bounds(ym_str: str) -> tuple[date, date]:
        y_m, m_m = map(int, ym_str.split("-"))
        s_d = date(y_m, m_m, 1)
        nxt = date(y_m + (1 if m_m == 12 else 0), 1 if m_m == 12 else m_m + 1, 1)
        return s_d, nxt - timedelta(days=1)

    if ps_layout == "Biểu đồ Dòng Tiền (POC/VA)":
        anchor_d = ps_today
        if not ps_live_raw.empty and "trade_date" in ps_live_raw.columns:
            anchor_d = max(ps_live_raw["trade_date"].dropna())
        ay, aw, _ = anchor_d.isocalendar()
        wk_start, wk_end = _week_bounds(f"{ay}-W{aw:02d}")
        mo_start, mo_end = _month_bounds(anchor_d.strftime("%Y-%m"))
        sess_d = (
            datetime.strptime(ps_avail["dates"][0], "%Y-%m-%d").date()
            if (ps_source == "Chỉ đọc MySQL" and ps_avail["dates"])
            else anchor_d
        )

        with ps_action_col2:
            st.caption(
                f"Chuyển tức thì **Khung Ngày (D) / Tuần (W) / Tháng (M)** ngay trên biểu đồ cho **{ps_symbol}**."
                + (f" • Giá tham chiếu phiên: **{ps_ref_session:,.2f}k**" if ps_ref_session > 0 else "")
            )

        panel_day = _build_panel_for_period("Phiên", sess_d, sess_d, is_session=True)
        panel_week = _build_panel_for_period(f"Tuần W{aw:02d}", wk_start, wk_end, is_session=False)
        panel_month = _build_panel_for_period(f"Tháng {anchor_d.strftime('%m/%Y')}", mo_start, mo_end, is_session=False)

        render_money_flow_profile_html(
            [
                {"key": "day", "label": "Khung Ngày (D)", "data": panel_day},
                {"key": "week", "label": "Khung Tuần (W)", "data": panel_week},
                {"key": "month", "label": "Khung Tháng (M)", "data": panel_month},
            ],
            active_key="day",
            default_top_n=ps_top_n,
        )
    elif ps_layout == "3 bảng gọn":
        with ps_action_col2:
            st.caption(
                f"Hiển thị đồng thời **Phiên gần nhất**, **Tuần ({ps_cur_week_str})** và **Tháng ({ps_cur_month_str})** cho **{ps_symbol}**."
                + (f" • Giá tham chiếu phiên: **{ps_ref_session:,.2f}k**" if ps_ref_session > 0 else "")
            )

        # Anchor week & month to live trade date if available (handles weekends / holidays cleanly)
        anchor_d = ps_today
        if not ps_live_raw.empty and "trade_date" in ps_live_raw.columns:
            anchor_d = max(ps_live_raw["trade_date"].dropna())
        ay, aw, _ = anchor_d.isocalendar()
        wk_start, wk_end = _week_bounds(f"{ay}-W{aw:02d}")
        mo_start, mo_end = _month_bounds(anchor_d.strftime("%Y-%m"))
        sess_d = (
            datetime.strptime(ps_avail["dates"][0], "%Y-%m-%d").date()
            if (ps_source == "Chỉ đọc MySQL" and ps_avail["dates"])
            else anchor_d
        )

        panel_day = _build_panel_for_period("Phiên", sess_d, sess_d, is_session=True)
        panel_week = _build_panel_for_period(f"Tuần W{aw:02d}", wk_start, wk_end, is_session=False)
        panel_month = _build_panel_for_period(f"Tháng {anchor_d.strftime('%m/%Y')}", mo_start, mo_end, is_session=False)

        render_price_step_panels_html([panel_day, panel_week, panel_month], compact_header=True)
    else:
        with ps_action_col2:
            sp_c1, sp_c2 = st.columns([1.2, 2.0])
            with sp_c1:
                ps_one_kind = st.selectbox("Chọn kỳ:", ["Phiên", "Tuần", "Tháng"], index=0, key="ps_one_kind")
            with sp_c2:
                if ps_one_kind == "Phiên":
                    if ps_avail["dates"]:
                        d_opts = list(dict.fromkeys([str(ps_today)] + ps_avail["dates"]))
                        d_pick = st.selectbox("Chọn ngày:", d_opts, index=0, key="ps_one_day")
                        one_s = one_e = datetime.strptime(d_pick, "%Y-%m-%d").date()
                    else:
                        one_s = one_e = st.date_input("Chọn ngày:", value=ps_today, key="ps_one_day_input")
                    one_lbl = "Phiên"
                elif ps_one_kind == "Tuần":
                    w_opts = list(dict.fromkeys([ps_cur_week_str] + ps_avail["weeks"]))
                    w_pick = st.selectbox("Chọn tuần (ISO):", w_opts, index=0, key="ps_one_week")
                    one_s, one_e = _week_bounds(w_pick)
                    one_lbl = f"Tuần {w_pick}"
                else:
                    m_opts = list(dict.fromkeys([ps_cur_month_str] + ps_avail["months"]))
                    m_pick = st.selectbox("Chọn tháng:", m_opts, index=0, key="ps_one_month")
                    one_s, one_e = _month_bounds(m_pick)
                    one_lbl = f"Tháng {m_pick}"

        is_latest_sess = (ps_one_kind == "Phiên" and ps_source == "Kết hợp Live + MySQL" and one_s == ps_today)
        single_panel = _build_panel_for_period(one_lbl, one_s, one_e, is_session=is_latest_sess)
        _, mid_col, _ = st.columns([0.12, 0.76, 0.12])
        with mid_col:
            render_price_step_panels_html([single_panel], compact_header=False)

    st.caption(
        "💡 **Lưu ý dữ liệu Tuần & Tháng:** API `vnstock` intraday chỉ trả về các lệnh khớp của phiên gần nhất. "
        "Để bảng **Tuần** và **Tháng** cộng dồn chính xác toàn bộ mức giá + Mua/Bán chủ động, hãy bật MySQL và nhấn **💾 Lưu phiên Live → MySQL** "
        "(hoặc **⚡ Đồng bộ cả rổ → MySQL** trong tab *Heatmap Đa Phiên*) sau mỗi phiên."
    )


# ===========================================================================
# TAB 3: ADVANCED VOLUME PROFILE, VALUE AREA & CVD (PHIÊN / NGÀY / TUẦN / THÁNG)
# ===========================================================================
with tab_vp:
    st.subheader("📊 Thanh Khoản 2 Bên Mua / Bán & Số Lệnh Theo Mức Giá")
    st.caption(
        "Phân tách **Tổng số tiền**, **Khối lượng**, **Số lượng lệnh** và **TB giá trị/lệnh** "
        "tại từng mức giá theo **Phiên / Ngày / Tuần / Tháng** (kết hợp Live `vnstock` + lịch sử MySQL)."
    )

    vc1, vc2, vc3, vc4 = st.columns([1.8, 1.8, 1.5, 1.5])
    with vc1:
        vp_sym_input = st.selectbox("Chọn mã cổ phiếu:", selected_tickers, index=0, key="vp_sym_select")
        vp_custom = st.text_input("Hoặc nhập mã khác:", value="", key="vp_sym_custom").strip().upper()
        vp_symbol = vp_custom if vp_custom else vp_sym_input
    with vc2:
        period_mode = st.selectbox(
            "Kỳ tổng hợp mức giá:",
            ["Phiên gần nhất", "Chọn ngày cụ thể", "Theo Tuần", "Theo Tháng", "Tùy chọn khoảng ngày"],
            index=0,
            key="vp_period_mode",
        )
        vp_source = st.radio(
            "Nguồn:",
            ["Kết hợp Live + MySQL", "Chỉ đọc MySQL"],
            horizontal=True,
            key="vp_source_mode",
        )
    with vc3:
        metric_mode = st.selectbox(
            "Chỉ số hiển thị chính:",
            ["value", "volume", "orders"],
            format_func=lambda k: {
                "value": "💰 Số tiền (Mua/Bán)",
                "volume": "📦 Khối lượng (cp)",
                "orders": "🧾 Số lượng lệnh",
            }[k],
            index=0,
            key="vp_metric_mode",
        )
        money_unit = st.selectbox(
            "Đơn vị tiền:",
            ["tỷ", "triệu", "VNĐ"],
            format_func=lambda u: f"{u} VNĐ" if u != "VNĐ" else "VNĐ",
            index=0,
            key="vp_money_unit",
        )
    with vc4:
        chart_style = st.selectbox(
            "Kiểu biểu đồ:",
            ["moneyflow", "butterfly", "stacked"],
            format_func=lambda k: {
                "moneyflow": "💎 Dòng tiền & POC/VA",
                "butterfly": "2 Bên Mua ↔ Bán",
                "stacked": "Xếp chồng + Delta",
            }[k],
            index=0,
            key="vp_chart_style",
        )
        bin_step_opt = st.selectbox(
            "Gộp bước giá (1k VNĐ)",
            [0.0, 0.05, 0.1, 0.2, 0.5, 1.0],
            format_func=lambda x: "Nguyên bản (tick)" if x == 0.0 else f"{x:.2f}k",
            index=0,
            key="vp_bin_step",
        )

    # Secondary period selector row
    today_d = date.today()
    avail_periods = get_available_periods_mysql(vp_symbol, mysql_config)
    start_sel, end_sel = today_d, today_d

    pc1, pc2, pc3, pc4 = st.columns([2.2, 1.3, 1.3, 1.2])
    with pc1:
        if period_mode == "Phiên gần nhất":
            st.caption("Tự động lấy phiên giao dịch mới nhất có dữ liệu.")
        elif period_mode == "Chọn ngày cụ thể":
            if avail_periods["dates"]:
                chosen_date_str = st.selectbox("Chọn ngày đã lưu:", avail_periods["dates"], index=0, key="vp_sel_day")
                start_sel = end_sel = datetime.strptime(chosen_date_str, "%Y-%m-%d").date()
            else:
                picked = st.date_input("Chọn ngày:", value=today_d, key="vp_pick_day")
                start_sel = end_sel = picked
        elif period_mode == "Theo Tuần":
            cur_iso = f"{today_d.isocalendar().year}-W{today_d.isocalendar().week:02d}"
            week_opts = list(dict.fromkeys([cur_iso] + avail_periods["weeks"]))
            chosen_week = st.selectbox("Chọn tuần (ISO):", week_opts, index=0, key="vp_sel_week")
            y_str, w_str = chosen_week.split("-W")
            start_sel = date.fromisocalendar(int(y_str), int(w_str), 1)
            end_sel = date.fromisocalendar(int(y_str), int(w_str), 7)
            st.caption(f"Khoảng tuần: **{start_sel}** → **{end_sel}**")
        elif period_mode == "Theo Tháng":
            cur_m = today_d.strftime("%Y-%m")
            month_opts = list(dict.fromkeys([cur_m] + avail_periods["months"]))
            chosen_month = st.selectbox("Chọn tháng:", month_opts, index=0, key="vp_sel_month")
            y_m, m_m = map(int, chosen_month.split("-"))
            start_sel = date(y_m, m_m, 1)
            next_m = date(y_m + (1 if m_m == 12 else 0), 1 if m_m == 12 else m_m + 1, 1)
            end_sel = next_m - timedelta(days=1)
            st.caption(f"Khoảng tháng: **{start_sel}** → **{end_sel}**")
        else:
            dr = st.date_input(
                "Chọn khoảng ngày:",
                value=(today_d - timedelta(days=14), today_d),
                key="vp_date_range",
            )
            if isinstance(dr, (list, tuple)) and len(dr) == 2:
                start_sel, end_sel = dr[0], dr[1]
            elif isinstance(dr, (list, tuple)) and len(dr) == 1:
                start_sel = end_sel = dr[0]
            else:
                start_sel = end_sel = dr

    with pc2:
        va_pct = st.slider("Value Area (%)", 60, 85, 70, 5, key="vp_va_pct") / 100.0
    with pc3:
        cvd_tf = st.selectbox("Khung CVD/VWAP", ["1min", "5min", "15min"], index=1, key="vp_cvd_tf")
    with pc4:
        whale_pct = st.slider("Lệnh lớn (P)", 85, 99, 95, key="vp_whale_pct")

    col_btn1, col_btn2 = st.columns([1.4, 3.6])
    with col_btn1:
        save_now = st.button("💾 Lưu phiên Live vào MySQL", width="stretch")

    profile_df = pd.DataFrame()
    flow_df = pd.DataFrame()
    whale_df = pd.DataFrame()
    vp_summary = {}
    session_breakdown = pd.DataFrame()
    raw_trades = pd.DataFrame()
    vp_status_note = ""

    # Fetch live raw ticks if Live mode enabled
    if vp_source == "Kết hợp Live + MySQL":
        with st.spinner(f"Đang tải khớp lệnh intraday & tổng hợp {vp_symbol}..."):
            raw_trades, vp_err = fetch_symbol_intraday_raw(vp_symbol, page_size=15000)
        if vp_err and raw_trades.empty:
            st.caption(f"ℹ️ Live intraday: {vp_err}")

    if period_mode == "Phiên gần nhất":
        if not raw_trades.empty and vp_source == "Kết hợp Live + MySQL":
            profile_df, flow_df, whale_df, vp_summary = compute_volume_profile_metrics(
                raw_trades,
                bin_step=bin_step_opt,
                value_area_pct=va_pct,
                resample_rule=cvd_tf,
                whale_percentile=float(whale_pct),
                latest_session_only=True,
            )
            vp_status_note = f"Phiên Live mới nhất ({vp_summary.get('trade_date', '')}) — chính xác từng lệnh khớp (Tiền + KL + Số lệnh 2 bên)."
            if auto_save_mysql and not profile_df.empty and vp_summary.get("trade_date"):
                ok, _ = save_profile_to_mysql(vp_symbol, vp_summary["trade_date"], profile_df, raw_trades, mysql_config)
                if ok:
                    st.toast(f"Đã tự động lưu {vp_symbol} vào MySQL.")
        else:
            if avail_periods["dates"]:
                latest_db_d = avail_periods["dates"][0]
                profile_df, flow_df, whale_df, vp_summary, session_breakdown, vp_status_note = load_period_price_depth(
                    vp_symbol, latest_db_d, latest_db_d, mysql_config,
                    live_raw_df=None, bin_step=bin_step_opt, value_area_pct=va_pct,
                    resample_rule=cvd_tf, whale_percentile=float(whale_pct),
                )
            else:
                vp_status_note = f"Chưa có dữ liệu phiên nào cho {vp_symbol} (Live & MySQL đều trống)."
    else:
        profile_df, flow_df, whale_df, vp_summary, session_breakdown, vp_status_note = load_period_price_depth(
            vp_symbol,
            str(start_sel),
            str(end_sel),
            mysql_config,
            live_raw_df=(raw_trades if (vp_source == "Kết hợp Live + MySQL" and not raw_trades.empty) else None),
            bin_step=bin_step_opt,
            value_area_pct=va_pct,
            resample_rule=cvd_tf,
            whale_percentile=float(whale_pct),
        )

    if save_now:
        if not raw_trades.empty:
            p_save, _, _, s_save = compute_volume_profile_metrics(raw_trades, bin_step=0.0, latest_session_only=True)
            if not p_save.empty and s_save.get("trade_date"):
                ok, msg = save_profile_to_mysql(vp_symbol, s_save["trade_date"], p_save, raw_trades, mysql_config)
                if ok:
                    st.success(f"✅ {msg} (đã lưu đầy đủ Tiền + Số lệnh Mua/Bán từng mức giá)")
                    st.session_state["mysql_ok"] = True
                else:
                    st.error(f"❌ {msg}")
        else:
            st.warning("Chưa có dữ liệu Live intraday để lưu vào MySQL.")

    if vp_status_note:
        if profile_df.empty:
            st.warning(f"⚠️ {vp_status_note}")
        else:
            st.info(f"ℹ️ {vp_status_note}")

    if not profile_df.empty and vp_summary:
        # Format money helper for KPIs
        def _fmt_money(bn_val: float) -> str:
            if money_unit == "VNĐ":
                return f"{bn_val * 1e9:,.0f} đ"
            if money_unit == "triệu":
                return f"{bn_val * 1e3:,.1f} tr"
            return f"{bn_val:,.2f} tỷ"

        p1, p2, p3, p4, p5, p6 = st.columns(6)
        p1.metric(
            "Tổng Tiền MUA 🟢",
            _fmt_money(vp_summary["buy_value_bn"]),
            f"{vp_summary['buy_value_pct']:.1f}% tổng tiền",
        )
        p2.metric(
            "Tổng Tiền BÁN 🔴",
            _fmt_money(vp_summary["sell_value_bn"]),
            f"{vp_summary['sell_value_pct']:.1f}% tổng tiền",
        )
        p3.metric(
            "Tiền Ròng (M − B)",
            _fmt_money(vp_summary["net_delta_value_bn"]),
            f"KL ròng {vp_summary['net_delta']:+,.0f}",
        )
        p4.metric(
            "Số lệnh Mua / Bán",
            f"{vp_summary['buy_trade_count']:,} / {vp_summary['sell_trade_count']:,}",
            f"Tổng {vp_summary['trade_count']:,} lệnh",
        )
        p5.metric(
            "TB / Lệnh (M ↔ B)",
            f"{vp_summary['avg_buy_order_tr']:,.1f} / {vp_summary['avg_sell_order_tr']:,.1f} tr",
            f"VWAP {vp_summary['vwap']:,.2f}k",
        )
        p6.metric(
            "POC & Value Area",
            f"{vp_summary['poc_price']:,.2f}k",
            f"VA {vp_summary['val']:,.2f}–{vp_summary['vah']:,.2f}",
        )

        if vp_summary.get("order_count_source") == "summary_total_only":
            st.caption("⚠️ Các phiên cũ trong MySQL chưa lưu tách `buy_trade_count`/`sell_trade_count`. Nhấn **Lưu phiên Live vào MySQL** (hoặc đồng bộ lại) để ghi đủ số lệnh cả 2 bên.")

        # Main price-level chart (Money Flow POC/VA, Butterfly 2-sided, or Stacked+Delta)
        if chart_style == "moneyflow":
            vp_ref_p, vp_ceil_p, vp_floor_p = 0.0, 0.0, 0.0
            if not board_df.empty:
                _vp_br = board_df[board_df["symbol"] == vp_symbol]
                if not _vp_br.empty:
                    _vr = _vp_br.iloc[0]
                    vp_ref_p = float(_vr["ref_price"]) if pd.notna(_vr.get("ref_price")) else 0.0
                    vp_ceil_p = float(_vr["ceiling"]) if pd.notna(_vr.get("ceiling")) else 0.0
                    vp_floor_p = float(_vr["floor"]) if pd.notna(_vr.get("floor")) else 0.0
            vp_mf_payload = build_panel_payload(
                profile_df,
                vp_summary,
                symbol=vp_symbol,
                period_label=period_mode,
                date_label=vp_summary.get("date_range_label", ""),
                ref_price=vp_ref_p,
                ceiling=vp_ceil_p,
                floor=vp_floor_p,
                source_note=f"{vp_summary.get('sessions_included', 1)} phiên",
                default_top_n=10,
            )
            mf_lbl = {
                "Phiên gần nhất": "Khung Ngày (D)",
                "Chọn ngày cụ thể": f"Ngày {start_sel}",
                "Theo Tuần": "Khung Tuần (W)",
                "Theo Tháng": "Khung Tháng (M)",
                "Tùy chọn khoảng ngày": f"{start_sel} → {end_sel}",
            }.get(period_mode, period_mode)
            render_money_flow_profile_html(
                [{"key": "current", "label": mf_lbl, "data": vp_mf_payload}],
                active_key="current",
                default_top_n=10,
            )
        elif chart_style == "butterfly":
            st.plotly_chart(
                plot_two_sided_liquidity_depth(profile_df, vp_summary, vp_symbol, metric_mode=metric_mode, money_unit=money_unit),
                width="stretch",
            )
        else:
            st.plotly_chart(
                plot_volume_profile_advanced(profile_df, vp_summary, vp_symbol, metric_mode=metric_mode, money_unit=money_unit),
                width="stretch",
            )

        # Dedicated Order Count + Avg Order Size Profile
        if vp_summary.get("buy_trade_count", 0) > 0 or vp_summary.get("sell_trade_count", 0) > 0:
            st.plotly_chart(plot_order_count_profile(profile_df, vp_symbol), width="stretch")

        # Per-session breakdown bar chart (great for Week / Month / Range)
        if not session_breakdown.empty:
            st.plotly_chart(
                plot_session_buy_sell_breakdown(session_breakdown, vp_symbol, metric_mode=metric_mode),
                width="stretch",
            )

        # Full price-level breakdown table: BOTH sides money + volume + orders + avg/order
        st.markdown(f"##### Bảng Chi Tiết Tiền, Khối Lượng & Số Lệnh 2 Bên Tại Từng Mức Giá — {vp_symbol} ({vp_summary.get('date_range_label', '')})")
        disp = profile_df.sort_values("price", ascending=False).copy()
        disp["Vùng"] = np.where(disp["is_poc"], "⭐ POC", np.where(disp["in_value_area"], "Value Area", "Ngoài VA"))

        if money_unit == "VNĐ":
            m_mult, m_lbl, m_fmt = 1e9, "VNĐ", "{:,.0f}"
        elif money_unit == "triệu":
            m_mult, m_lbl, m_fmt = 1e3, "tr", "{:,.1f}"
        else:
            m_mult, m_lbl, m_fmt = 1.0, "tỷ", "{:,.2f}"

        tbl_df = pd.DataFrame(
            {
                "Giá (k)": disp["price"],
                "Vùng": disp["Vùng"],
                f"Tiền Mua ({m_lbl})": disp["buy_value_bn"] * m_mult,
                "KL Mua": disp["buy_volume"],
                "Lệnh Mua": disp["buy_trade_count"],
                "TB Mua (tr)": disp["avg_buy_order_tr"],
                f"Tiền Bán ({m_lbl})": disp["sell_value_bn"] * m_mult,
                "KL Bán": disp["sell_volume"],
                "Lệnh Bán": disp["sell_trade_count"],
                "TB Bán (tr)": disp["avg_sell_order_tr"],
                f"Tổng Tiền ({m_lbl})": disp["value_bn"] * m_mult,
                "Tổng KL": disp["total_volume"],
                "Tổng Lệnh": disp["trade_count"],
                f"Ròng ({m_lbl})": disp["delta_value_bn"] * m_mult,
                "Tỷ trọng (%)": disp["value_ratio_pct"],
                "Trạng thái": disp["imbalance_flag"],
            }
        )
        fmt_map = {
            "Giá (k)": "{:,.2f}",
            f"Tiền Mua ({m_lbl})": m_fmt,
            "KL Mua": "{:,.0f}",
            "Lệnh Mua": "{:,.0f}",
            "TB Mua (tr)": "{:,.1f}",
            f"Tiền Bán ({m_lbl})": m_fmt,
            "KL Bán": "{:,.0f}",
            "Lệnh Bán": "{:,.0f}",
            "TB Bán (tr)": "{:,.1f}",
            f"Tổng Tiền ({m_lbl})": m_fmt,
            "Tổng KL": "{:,.0f}",
            "Tổng Lệnh": "{:,.0f}",
            f"Ròng ({m_lbl})": "{:+,.2f}" if money_unit == "tỷ" else ("{:+,.1f}" if money_unit == "triệu" else "{:+,.0f}"),
            "Tỷ trọng (%)": "{:.2f}%",
        }
        st.dataframe(tbl_df.style.format(fmt_map), width="stretch", height=400, hide_index=True)

        csv_vp = tbl_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            f"📥 Xuất bảng thanh khoản 2 bên {vp_symbol} (CSV)",
            data=csv_vp,
            file_name=f"liquidity_depth_{vp_symbol}_{start_sel}_{end_sel}.csv",
            mime="text/csv",
        )

        # Intraday VWAP / CVD + Whale trades table
        if not flow_df.empty:
            st.markdown("---")
            show_w = st.checkbox("Hiển thị điểm lệnh lớn (Cá mập) trên biểu đồ VWAP/CVD", value=True)
            st.plotly_chart(plot_cvd_and_vwap(flow_df, whale_df, vp_symbol, show_whales=show_w), width="stretch")

            if whale_df is not None and not whale_df.empty:
                with st.expander(f"🐋 Xem danh sách lệnh lớn (≥ {vp_summary.get('whale_threshold', 0):,.0f} cp — {len(whale_df)} lệnh)", expanded=False):
                    w_disp = whale_df[["time", "price", "volume", "value_tr_vnd", "cat"]].head(80).copy()
                    w_disp["time"] = w_disp["time"].dt.strftime("%d/%m %H:%M:%S")
                    w_disp["cat"] = w_disp["cat"].map({"buy": "🟢 MUA", "sell": "🔴 BÁN", "other": "⚪ KHÁC"})
                    st.dataframe(
                        w_disp.rename(
                            columns={
                                "time": "Thời gian",
                                "price": "Giá (k)",
                                "volume": "KL",
                                "value_tr_vnd": "Giá trị (tr)",
                                "cat": "Phe",
                            }
                        ).style.format({"Giá (k)": "{:,.2f}", "KL": "{:,.0f}", "Giá trị (tr)": "{:,.1f}"}),
                        width="stretch",
                        height=300,
                        hide_index=True,
                    )

    # Always-available Historical Liquidity by Day / Week / Month (OHLCV)
    st.markdown("---")
    st.markdown(f"#### 📅 Thanh Khoản Lịch Sử Theo Ngày / Tuần / Tháng — {vp_symbol} (Từ nến OHLCV)")
    st.caption("Hoạt động ngay cả khi MySQL chưa lưu nhiều phiên. GTGD được ước tính bằng `((High+Low+Close)/3) × KL`. Để tách chính xác **Tiền Mua/Bán & Số lệnh theo từng mức giá** qua nhiều tuần/tháng, hãy đồng bộ dữ liệu intraday vào MySQL mỗi phiên.")

    hc1, hc2 = st.columns([2, 2])
    with hc1:
        hist_period = st.radio(
            "Gộp theo kỳ:",
            ["1D", "1W", "1M"],
            format_func=lambda k: {"1D": "Ngày", "1W": "Tuần", "1M": "Tháng"}[k],
            horizontal=True,
            key="vp_hist_period",
        )
    with hc2:
        hist_window = st.selectbox(
            "Khoảng thời gian lịch sử:",
            [90, 180, 365, 730],
            format_func=lambda d: {90: "3 Tháng", 180: "6 Tháng", 365: "1 Năm", 730: "2 Năm"}[d],
            index=1,
            key="vp_hist_window",
        )

    period_lbl = {"1D": "Ngày", "1W": "Tuần", "1M": "Tháng"}[hist_period]
    hist_liq_df, h_err = fetch_symbol_period_liquidity_history(vp_symbol, period_type=hist_period, days=hist_window)
    if not hist_liq_df.empty:
        st.plotly_chart(plot_symbol_period_liquidity(hist_liq_df, vp_symbol, period_label=period_lbl), width="stretch")
        with st.expander(f"Xem bảng tổng hợp GTGD theo {period_lbl.lower()}", expanded=False):
            h_show = hist_liq_df.sort_values("period_key", ascending=False)[
                ["label", "sessions", "close", "change_pct", "volume", "est_value_bn", "up_val_bn", "down_val_bn", "val_ratio_ma"]
            ].rename(
                columns={
                    "label": period_lbl,
                    "sessions": "Số phiên",
                    "close": "Giá đóng (k)",
                    "change_pct": "Biến động (%)",
                    "volume": "Tổng KL",
                    "est_value_bn": "Tổng GTGD (tỷ)",
                    "up_val_bn": "Tiền phiên tăng (tỷ)",
                    "down_val_bn": "Tiền phiên giảm (tỷ)",
                    "val_ratio_ma": "Hệ số / TB",
                }
            )
            st.dataframe(
                h_show.style.format(
                    {
                        "Giá đóng (k)": "{:,.2f}",
                        "Biến động (%)": "{:+.2f}%",
                        "Tổng KL": "{:,.0f}",
                        "Tổng GTGD (tỷ)": "{:,.1f}",
                        "Tiền phiên tăng (tỷ)": "{:,.1f}",
                        "Tiền phiên giảm (tỷ)": "{:,.1f}",
                        "Hệ số / TB": "{:.2f}x",
                    },
                    na_rep="—",
                ),
                width="stretch",
                height=300,
                hide_index=True,
            )
    elif h_err:
        st.info(f"ℹ️ {h_err}")


# ===========================================================================
# TAB 4: MULTI-SESSION LIQUIDITY HEATMAP (MYSQL)
# ===========================================================================
with tab_heat:
    st.subheader("🔥 Heatmap Mật Độ Thanh Khoản Đa Phiên & Dịch Chuyển POC")
    st.caption("Tận dụng dữ liệu bảng `price_depth_summary` đã lưu qua nhiều phiên trong MySQL để phát hiện vùng tích lũy / phân phối dài hạn.")

    ch1, ch2, ch3, ch4 = st.columns([2, 2, 1.5, 1.5])
    with ch1:
        hm_sym = st.selectbox("Chọn mã cổ phiếu:", selected_tickers, index=0, key="hm_sym")
    with ch2:
        hm_metric = st.radio(
            "Chỉ số hiển thị:",
            ["total_volume", "delta"],
            format_func=lambda k: "Tổng khối lượng khớp" if k == "total_volume" else "Delta chủ động (Mua−Bán)",
            horizontal=True,
        )
    with ch3:
        hm_days = st.slider("Số phiên gần nhất", 3, 30, 15)
    with ch4:
        st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
        sync_all_btn = st.button("⚡ Đồng bộ cả rổ → MySQL", width="stretch", type="primary")

    if sync_all_btn:
        with st.spinner(f"Đang tải và lưu Volume Profile cho {len(selected_tickers)} mã vào MySQL..."):
            ok_cnt, errs = batch_sync_profiles_to_mysql(selected_tickers, mysql_config, page_size=8000, max_workers=4)
        if ok_cnt > 0:
            st.success(f"✅ Đã đồng bộ thành công **{ok_cnt}/{len(selected_tickers)}** mã vào MySQL.")
            st.session_state["mysql_ok"] = True
        if errs:
            with st.expander(f"Xem {len(errs)} lỗi/bỏ qua"):
                for e in errs[:20]:
                    st.text(e)

    multi_df, poc_df, hm_err = load_multisession_depth_from_mysql(hm_sym, mysql_config, max_sessions=hm_days)
    if not multi_df.empty:
        st.plotly_chart(plot_multisession_depth_heatmap(multi_df, poc_df, hm_sym, metric=hm_metric), width="stretch")
        if not poc_df.empty:
            st.markdown("##### Bảng Dịch chuyển POC theo Phiên")
            st.dataframe(
                poc_df.rename(
                    columns={
                        "trade_date": "Ngày",
                        "poc_price": "POC (k)",
                        "poc_volume": "KL tại POC",
                        "session_volume": "Tổng KL phiên",
                        "session_delta": "Delta phiên",
                    }
                ).style.format(
                    {
                        "POC (k)": "{:,.2f}",
                        "KL tại POC": "{:,.0f}",
                        "Tổng KL phiên": "{:,.0f}",
                        "Delta phiên": "{:+,.0f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
    else:
        st.info(
            f"ℹ️ {hm_err}\n\n"
            "💡 **Cách dùng:** Đảm bảo MySQL đang chạy → mở mục **Cấu hình MySQL** ở thanh bên trái để kiểm tra → "
            "nhấn **⚡ Đồng bộ cả rổ → MySQL** mỗi ngày sau phiên để xây dựng bản đồ nhiệt đa phiên."
        )

    saved_sessions = list_saved_sessions_mysql(mysql_config)
    if not saved_sessions.empty:
        st.markdown("---")
        st.markdown("##### Các phiên hiện có trong MySQL")
        st.dataframe(saved_sessions, width="stretch", height=260, hide_index=True)
        csv_bytes = saved_sessions.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 Xuất danh sách phiên (CSV)",
            data=csv_bytes,
            file_name=f"liquidity_sessions_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 5: SCREENER & LIQUIDITY MATRIX
# ===========================================================================
with tab_scan:
    st.subheader("🔎 Ma Trận Tương Quan & Screener Thanh Khoản")
    if board_df.empty:
        st.warning("Chưa có dữ liệu bảng giá để lọc.")
    else:
        st.plotly_chart(plot_imbalance_vs_change_scatter(board_df), width="stretch")

        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sec_filter = st.multiselect("Lọc theo Ngành", sorted(board_df["sector"].unique()), default=[])
        with f2:
            status_filter = st.multiselect("Trạng thái giá", ["Trần", "Tăng", "Tham chiếu", "Giảm", "Sàn"], default=[])
        with f3:
            min_val = st.number_input("GTGD tối thiểu (tỷ VNĐ)", min_value=0.0, value=0.0, step=10.0)
        with f4:
            obi_range = st.slider("Khoảng OBI (%)", -100, 100, (-100, 100))

        filt = board_df.copy()
        if sec_filter:
            filt = filt[filt["sector"].isin(sec_filter)]
        if status_filter:
            filt = filt[filt["price_status"].isin(status_filter)]
        if min_val > 0:
            filt = filt[filt["accumulated_value_bn"] >= min_val]
        filt = filt[
            (filt["orderbook_imbalance"] * 100.0 >= obi_range[0])
            & (filt["orderbook_imbalance"] * 100.0 <= obi_range[1])
        ]
        filt = filt.sort_values("accumulated_value_bn", ascending=False).reset_index(drop=True)

        show_cols = [
            "symbol", "sector", "match_price", "change_pct", "accumulated_volume",
            "accumulated_value_bn", "rel_vol_2w", "total_bid_vol", "total_ask_vol",
            "orderbook_imbalance", "spread_bps", "foreign_net_value_bn", "price_status",
        ]
        show_df = filt[show_cols].copy()
        show_df["orderbook_imbalance"] = show_df["orderbook_imbalance"] * 100.0
        show_df = show_df.rename(
            columns={
                "symbol": "Mã",
                "sector": "Ngành",
                "match_price": "Giá (k)",
                "change_pct": "Thay đổi (%)",
                "accumulated_volume": "Tổng KL",
                "accumulated_value_bn": "GTGD (tỷ)",
                "rel_vol_2w": "KL/TB2W",
                "total_bid_vol": "KL Bid",
                "total_ask_vol": "KL Ask",
                "orderbook_imbalance": "OBI (%)",
                "spread_bps": "Spread (bps)",
                "foreign_net_value_bn": "NN ròng (tỷ)",
                "price_status": "Trạng thái",
            }
        )

        st.caption(f"Hiển thị **{len(show_df)}/{len(board_df)}** mã khớp điều kiện lọc.")
        st.dataframe(
            show_df.style.format(
                {
                    "Giá (k)": "{:,.2f}",
                    "Thay đổi (%)": "{:+.2f}%",
                    "Tổng KL": "{:,.0f}",
                    "GTGD (tỷ)": "{:,.1f}",
                    "KL/TB2W": "{:.2f}x",
                    "KL Bid": "{:,.0f}",
                    "KL Ask": "{:,.0f}",
                    "OBI (%)": "{:+.1f}%",
                    "Spread (bps)": "{:.1f}",
                    "NN ròng (tỷ)": "{:+,.1f}",
                },
                na_rep="—",
            ),
            width="stretch",
            height=440,
            hide_index=True,
        )

        csv_scr = show_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "📥 Xuất kết quả Screener (CSV)",
            data=csv_scr,
            file_name=f"liquidity_screener_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
        )
