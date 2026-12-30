"""
Data layer & analytics engine for Stock & Market Liquidity Depth Dashboard.
Supports live vnstock (VCI) data + optional MySQL persistence with graceful fallback.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from vnstock import Quote, Trading

try:
    from data_loader import PRESET_GROUPS as BASE_PRESET_GROUPS
except Exception:
    BASE_PRESET_GROUPS = {
        "VN30": [
            "ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG",
            "MBB", "MSN", "MWG", "PLX", "POW", "SAB", "SHB", "SSB", "SSI", "STB",
            "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE",
        ],
        "Ngân hàng": ["ACB", "BID", "CTG", "HDB", "MBB", "SHB", "SSB", "STB", "TCB", "TPB", "VCB", "VIB", "VPB"],
        "Chứng khoán": ["SSI", "VND", "HCM", "VCI", "SHS", "FTS", "MBS", "VIX"],
        "Bất động sản": ["VHM", "VIC", "VRE", "NVL", "PDR", "DIG", "DXG", "KDH", "NLG"],
        "Thép & Vật liệu": ["HPG", "HSG", "NKG"],
        "Công nghệ & Bán lẻ": ["FPT", "MWG", "FRT", "DGW", "PET"],
    }

# Extended sector groups for broader market liquidity coverage
EXTRA_GROUPS: Dict[str, List[str]] = {
    "Dầu khí & Năng lượng": ["GAS", "PLX", "PVD", "PVS", "POW", "REE", "NT2", "PC1"],
    "Tiêu dùng & Thực phẩm": ["VNM", "MSN", "SAB", "DBC", "MCH", "QNS"],
    "Hóa chất & KCN": ["GVR", "DGC", "DPM", "DCM", "KBC", "IDC", "SZC", "VGC"],
    "Hàng không & Bảo hiểm": ["VJC", "HVN", "BVH", "GMD", "HAH"],
}

MARKET_GROUPS: Dict[str, List[str]] = {**BASE_PRESET_GROUPS, **EXTRA_GROUPS}

# Build deduplicated all-market liquid basket
_all_tickers: List[str] = []
for _group_list in MARKET_GROUPS.values():
    for _t in _group_list:
        if _t not in _all_tickers:
            _all_tickers.append(_t)
MARKET_GROUPS["Toàn rổ thanh khoản (~65 mã)"] = _all_tickers

# Priority sector mapping (first match excluding VN30 & All-market)
DEFAULT_SECTOR_MAP: Dict[str, str] = {}
for _sec_name, _sec_tickers in MARKET_GROUPS.items():
    if _sec_name in ("VN30", "Toàn rổ thanh khoản (~65 mã)"):
        continue
    for _sym in _sec_tickers:
        DEFAULT_SECTOR_MAP.setdefault(_sym.upper(), _sec_name)

INDEX_OPTIONS: Dict[str, str] = {
    "VNINDEX": "VN-Index (HOSE)",
    "VN30": "VN30-Index",
    "HNXINDEX": "HNX-Index",
    "UPCOMINDEX": "UPCOM-Index",
    "VNFIN": "VNFIN (Tài chính)",
    "VNREAL": "VNREAL (Bất động sản)",
    "VNIND": "VNIND (Công nghiệp)",
    "VNMAT": "VNMAT (Vật liệu)",
}


# ---------------------------------------------------------------------------
# Helpers: column normalization & unit standardization
# ---------------------------------------------------------------------------

def _flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [
            "_".join(str(p).strip() for p in col if str(p).strip() not in ("", "None"))
            for col in out.columns.to_list()
        ]
    out.columns = [str(c).strip().lower() for c in out.columns]
    return out


def _pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = list(df.columns)
    for cand in candidates:
        c_low = cand.lower()
        if c_low in cols:
            return c_low
    # Fallback suffix matching
    for cand in candidates:
        c_low = cand.lower()
        for col in cols:
            if col.endswith("_" + c_low) or col.endswith(c_low):
                return col
    return None


def _to_numeric(series: Optional[pd.Series], default: float = 0.0, length: int = 0) -> pd.Series:
    if series is None:
        return pd.Series([default] * length, dtype="float64")
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _prices_to_k_vnd(series: pd.Series) -> pd.Series:
    """Normalize Vietnamese equity prices to 1,000 VND units (e.g., 135.5 for 135,500 VND)."""
    s = pd.to_numeric(series, errors="coerce")
    non_zero = s.dropna()
    non_zero = non_zero[non_zero > 0]
    if not non_zero.empty and non_zero.median() >= 1000:
        return s / 1000.0
    return s


def _normalize_match_category(val) -> str:
    s = str(val).strip().lower()
    if s in ("buy", "mua", "b", "bu", "mb"):
        return "buy"
    if s in ("sell", "bán", "ban", "s", "sd", "ms"):
        return "sell"
    return "other"


def get_sector_for_symbol(symbol: str) -> str:
    return DEFAULT_SECTOR_MAP.get(str(symbol).upper(), "Khác")


# ---------------------------------------------------------------------------
# 1. Orderbook / Price Board Depth (vnstock Trading.price_board)
# ---------------------------------------------------------------------------

def _normalize_price_board(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()

    df = _flatten_cols(raw_df)
    n = len(df)

    sym_col = _pick_col(df, ["listing_symbol", "symbol", "ticker"])
    if sym_col is None:
        return pd.DataFrame()

    ex_col = _pick_col(df, ["listing_exchange", "exchange", "board"])
    ref_col = _pick_col(df, ["listing_ref_price", "ref_price", "reference_price"])
    ceil_col = _pick_col(df, ["listing_ceiling", "ceiling", "ceiling_price"])
    floor_col = _pick_col(df, ["listing_floor", "floor", "floor_price"])
    avg_2w_col = _pick_col(df, ["listing_avg_match_volume2_week", "avg_match_volume_2w", "avg_match_volume2_week"])
    organ_col = _pick_col(df, ["listing_organ_name", "organ_name"])

    match_price_col = _pick_col(df, ["match_match_price", "match_price", "close_price"])
    match_vol_col = _pick_col(df, ["match_match_vol", "match_volume", "match_vol"])
    acc_vol_col = _pick_col(df, ["match_accumulated_volume", "accumulated_volume", "total_volume"])
    acc_val_col = _pick_col(df, ["match_accumulated_value", "accumulated_value", "total_value"])
    fb_vol_col = _pick_col(df, ["match_foreign_buy_volume", "foreign_buy_volume"])
    fs_vol_col = _pick_col(df, ["match_foreign_sell_volume", "foreign_sell_volume"])
    high_col = _pick_col(df, ["match_highest", "highest", "high_price"])
    low_col = _pick_col(df, ["match_lowest", "lowest", "low_price"])
    open_col = _pick_col(df, ["match_open_price", "open_price"])
    avg_price_col = _pick_col(df, ["match_avg_match_price", "avg_match_price"])

    out = pd.DataFrame()
    out["symbol"] = df[sym_col].astype(str).str.upper().str.strip()
    out["exchange"] = df[ex_col].astype(str).str.upper().str.strip() if ex_col else "HOSE"
    out["organ_name"] = df[organ_col].astype(str) if organ_col else out["symbol"]
    out["sector"] = out["symbol"].map(get_sector_for_symbol)

    out["ref_price"] = _prices_to_k_vnd(df[ref_col]) if ref_col else np.nan
    out["ceiling"] = _prices_to_k_vnd(df[ceil_col]) if ceil_col else np.nan
    out["floor"] = _prices_to_k_vnd(df[floor_col]) if floor_col else np.nan
    out["match_price"] = _prices_to_k_vnd(df[match_price_col]) if match_price_col else np.nan
    out["open_price"] = _prices_to_k_vnd(df[open_col]) if open_col else np.nan
    out["high_price"] = _prices_to_k_vnd(df[high_col]) if high_col else np.nan
    out["low_price"] = _prices_to_k_vnd(df[low_col]) if low_col else np.nan
    out["avg_match_price"] = _prices_to_k_vnd(df[avg_price_col]) if avg_price_col else np.nan

    # Use ref_price if match_price is 0 or NaN (pre-open / no trade yet)
    out["match_price"] = out["match_price"].where(out["match_price"] > 0, out["ref_price"])
    out["change_abs"] = (out["match_price"] - out["ref_price"]).fillna(0.0)
    out["change_pct"] = np.where(
        out["ref_price"] > 0,
        (out["match_price"] - out["ref_price"]) / out["ref_price"] * 100.0,
        0.0,
    )

    out["match_vol"] = _to_numeric(df[match_vol_col] if match_vol_col else None, 0.0, n)
    out["accumulated_volume"] = _to_numeric(df[acc_vol_col] if acc_vol_col else None, 0.0, n)
    out["foreign_buy_volume"] = _to_numeric(df[fb_vol_col] if fb_vol_col else None, 0.0, n)
    out["foreign_sell_volume"] = _to_numeric(df[fs_vol_col] if fs_vol_col else None, 0.0, n)
    out["foreign_net_volume"] = out["foreign_buy_volume"] - out["foreign_sell_volume"]
    out["avg_volume_2w"] = _to_numeric(df[avg_2w_col] if avg_2w_col else None, np.nan, n)

    # Estimate & sanity-check accumulated_value in billion VND (tỷ VNĐ)
    price_for_val = out["avg_match_price"].where(out["avg_match_price"] > 0, out["match_price"]).fillna(0.0)
    est_val_bn = out["accumulated_volume"] * price_for_val * 1000.0 / 1e9  # price in k VND -> *1000 = VND
    if acc_val_col:
        raw_val = _to_numeric(df[acc_val_col], np.nan, n)
        # Detect unit scale by comparing median ratio to est_val_bn
        valid_mask = (est_val_bn > 0.01) & (raw_val > 0)
        if valid_mask.any():
            ratio = (raw_val[valid_mask] / est_val_bn[valid_mask]).median()
            if ratio > 1e7:
                val_bn = raw_val / 1e9  # raw is VND
            elif ratio > 1e4:
                val_bn = raw_val / 1e6  # raw is thousand VND
            elif ratio > 1e1:
                val_bn = raw_val / 1e3  # raw is million VND
            else:
                val_bn = raw_val  # raw already in billion VND
            out["accumulated_value_bn"] = val_bn.where(val_bn > 0, est_val_bn).fillna(est_val_bn)
        else:
            out["accumulated_value_bn"] = est_val_bn
    else:
        out["accumulated_value_bn"] = est_val_bn

    out["foreign_net_value_bn"] = out["foreign_net_volume"] * price_for_val * 1000.0 / 1e9

    # Relative volume vs 2-week average
    out["rel_vol_2w"] = np.where(
        out["avg_volume_2w"].fillna(0) > 0,
        out["accumulated_volume"] / out["avg_volume_2w"],
        np.nan,
    )

    # Extract Bid/Ask levels (dynamically up to level 10, usually 3 levels on HOSE/HNX)
    bid_vol_cols: List[str] = []
    ask_vol_cols: List[str] = []
    for lvl in range(1, 11):
        bp_col = _pick_col(df, [f"bid_ask_bid_{lvl}_price", f"bid_{lvl}_price"])
        bv_col = _pick_col(df, [f"bid_ask_bid_{lvl}_volume", f"bid_{lvl}_volume"])
        ap_col = _pick_col(df, [f"bid_ask_ask_{lvl}_price", f"ask_{lvl}_price"])
        av_col = _pick_col(df, [f"bid_ask_ask_{lvl}_volume", f"ask_{lvl}_volume"])

        if bp_col or bv_col:
            out[f"bid_{lvl}_price"] = _prices_to_k_vnd(df[bp_col]) if bp_col else np.nan
            out[f"bid_{lvl}_volume"] = _to_numeric(df[bv_col] if bv_col else None, 0.0, n)
            bid_vol_cols.append(f"bid_{lvl}_volume")
        if ap_col or av_col:
            out[f"ask_{lvl}_price"] = _prices_to_k_vnd(df[ap_col]) if ap_col else np.nan
            out[f"ask_{lvl}_volume"] = _to_numeric(df[av_col] if av_col else None, 0.0, n)
            ask_vol_cols.append(f"ask_{lvl}_volume")

    out["total_bid_vol"] = out[bid_vol_cols].sum(axis=1) if bid_vol_cols else 0.0
    out["total_ask_vol"] = out[ask_vol_cols].sum(axis=1) if ask_vol_cols else 0.0
    total_book = out["total_bid_vol"] + out["total_ask_vol"]
    out["orderbook_imbalance"] = np.where(
        total_book > 0,
        (out["total_bid_vol"] - out["total_ask_vol"]) / total_book,
        0.0,
    )
    out["bid_ask_ratio"] = np.where(
        out["total_ask_vol"] > 0,
        out["total_bid_vol"] / out["total_ask_vol"],
        np.where(out["total_bid_vol"] > 0, np.inf, 1.0),
    )

    # Best bid/ask & spread
    if "bid_1_price" in out.columns and "ask_1_price" in out.columns:
        b1 = out["bid_1_price"].where(out["bid_1_price"] > 0, np.nan)
        a1 = out["ask_1_price"].where(out["ask_1_price"] > 0, np.nan)
        mid = (b1 + a1) / 2.0
        out["spread_abs"] = (a1 - b1).where((a1 > 0) & (b1 > 0), np.nan)
        out["spread_bps"] = np.where(mid > 0, out["spread_abs"] / mid * 10000.0, np.nan)
    else:
        out["spread_abs"] = np.nan
        out["spread_bps"] = np.nan

    # Status tag (Ceil / Up / Ref / Down / Floor)
    def _status(r):
        mp, rp, cp, fp = r["match_price"], r["ref_price"], r["ceiling"], r["floor"]
        if pd.notna(cp) and cp > 0 and pd.notna(mp) and abs(mp - cp) < 1e-4:
            return "Trần"
        if pd.notna(fp) and fp > 0 and pd.notna(mp) and abs(mp - fp) < 1e-4:
            return "Sàn"
        if pd.isna(rp) or rp <= 0 or pd.isna(mp):
            return "Tham chiếu"
        if mp > rp + 1e-4:
            return "Tăng"
        if mp < rp - 1e-4:
            return "Giảm"
        return "Tham chiếu"

    out["price_status"] = out.apply(_status, axis=1)
    out = out.drop_duplicates(subset=["symbol"]).reset_index(drop=True)
    out.attrs["fetched_at"] = datetime.now().strftime("%H:%M:%S %d/%m/%Y")
    return out


@st.cache_data(ttl=60, show_spinner=False)
def fetch_price_board_snapshot(symbols: Tuple[str, ...]) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Fetch live price board + 3-level orderbook depth from vnstock VCI.
    Returns (normalized_df, error_message_or_None).
    """
    clean_syms = [str(s).upper().strip() for s in symbols if str(s).strip()]
    if not clean_syms:
        return pd.DataFrame(), "Danh sách mã rỗng."

    try:
        trading = Trading(source="VCI", show_log=False)
        chunks = [clean_syms[i : i + 45] for i in range(0, len(clean_syms), 45)]
        dfs = []
        for ch in chunks:
            part = trading.price_board(symbols_list=ch, flatten_columns=True)
            if part is not None and not part.empty:
                dfs.append(part)
        if not dfs:
            return pd.DataFrame(), "VCI không trả về dữ liệu bảng giá (có thể ngoài giờ hoặc mất kết nối)."
        combined = pd.concat(dfs, ignore_index=True)
        norm = _normalize_price_board(combined)
        if norm.empty:
            return pd.DataFrame(), "Không thể chuẩn hóa dữ liệu bảng giá từ VCI."
        return norm, None
    except Exception as exc:
        return pd.DataFrame(), f"Lỗi khi tải bảng giá/sổ lệnh từ vnstock: {exc}"


def build_orderbook_ladder(row: pd.Series) -> pd.DataFrame:
    """Build tidy bid/ask ladder dataframe with cumulative volumes for a single stock."""
    bid_rows = []
    ask_rows = []

    for lvl in range(1, 11):
        bp_col = f"bid_{lvl}_price"
        bv_col = f"bid_{lvl}_volume"
        if bp_col in row.index and bv_col in row.index:
            p = row[bp_col]
            v = float(row[bv_col]) if pd.notna(row[bv_col]) else 0.0
            if (pd.notna(p) and float(p) > 0) or v > 0:
                bid_rows.append(
                    {
                        "side": "BID",
                        "level": lvl,
                        "price": float(p) if pd.notna(p) else np.nan,
                        "volume": v,
                    }
                )

        ap_col = f"ask_{lvl}_price"
        av_col = f"ask_{lvl}_volume"
        if ap_col in row.index and av_col in row.index:
            p = row[ap_col]
            v = float(row[av_col]) if pd.notna(row[av_col]) else 0.0
            if (pd.notna(p) and float(p) > 0) or v > 0:
                ask_rows.append(
                    {
                        "side": "ASK",
                        "level": lvl,
                        "price": float(p) if pd.notna(p) else np.nan,
                        "volume": v,
                    }
                )

    bid_df = pd.DataFrame(bid_rows)
    if not bid_df.empty:
        bid_df = bid_df.sort_values("level", ascending=True).reset_index(drop=True)
        bid_df["cum_volume"] = bid_df["volume"].cumsum()
        total_b = bid_df["volume"].sum()
        bid_df["pct_of_side"] = (bid_df["volume"] / total_b * 100.0) if total_b > 0 else 0.0
        bid_df["value_bn"] = bid_df["price"].fillna(0.0) * bid_df["volume"] * 1000.0 / 1e9

    ask_df = pd.DataFrame(ask_rows)
    if not ask_df.empty:
        ask_df = ask_df.sort_values("level", ascending=True).reset_index(drop=True)
        ask_df["cum_volume"] = ask_df["volume"].cumsum()
        total_a = ask_df["volume"].sum()
        ask_df["pct_of_side"] = (ask_df["volume"] / total_a * 100.0) if total_a > 0 else 0.0
        ask_df["value_bn"] = ask_df["price"].fillna(0.0) * ask_df["volume"] * 1000.0 / 1e9

    return pd.concat([bid_df, ask_df], ignore_index=True) if (not bid_df.empty or not ask_df.empty) else pd.DataFrame()


def compute_market_breadth_from_board(board_df: pd.DataFrame) -> Tuple[dict, pd.DataFrame]:
    """Compute liquidity-weighted market breadth and sector-level liquidity aggregates."""
    if board_df is None or board_df.empty:
        return {}, pd.DataFrame()

    df = board_df.copy()
    is_adv = df["price_status"].isin(["Tăng", "Trần"])
    is_dec = df["price_status"].isin(["Giảm", "Sàn"])
    is_unc = df["price_status"] == "Tham chiếu"

    total_val = float(df["accumulated_value_bn"].sum())
    total_vol = float(df["accumulated_volume"].sum())
    total_bid = float(df["total_bid_vol"].sum())
    total_ask = float(df["total_ask_vol"].sum())

    summary = {
        "count": int(len(df)),
        "advancers": int(is_adv.sum()),
        "decliners": int(is_dec.sum()),
        "unchanged": int(is_unc.sum()),
        "ceilings": int((df["price_status"] == "Trần").sum()),
        "floors": int((df["price_status"] == "Sàn").sum()),
        "total_value_bn": total_val,
        "total_volume": total_vol,
        "value_advancers_bn": float(df.loc[is_adv, "accumulated_value_bn"].sum()),
        "value_decliners_bn": float(df.loc[is_dec, "accumulated_value_bn"].sum()),
        "value_unchanged_bn": float(df.loc[is_unc, "accumulated_value_bn"].sum()),
        "foreign_net_bn": float(df["foreign_net_value_bn"].sum()),
        "total_bid_vol": total_bid,
        "total_ask_vol": total_ask,
        "market_obi": ((total_bid - total_ask) / (total_bid + total_ask)) if (total_bid + total_ask) > 0 else 0.0,
    }

    # Sector aggregation
    def _w_change(g):
        w = g["accumulated_value_bn"]
        return float((g["change_pct"] * w).sum() / w.sum()) if w.sum() > 0 else float(g["change_pct"].mean())

    sector_rows = []
    for sec, grp in df.groupby("sector"):
        sb = float(grp["total_bid_vol"].sum())
        sa = float(grp["total_ask_vol"].sum())
        sector_rows.append(
            {
                "sector": sec,
                "count": int(len(grp)),
                "total_value_bn": float(grp["accumulated_value_bn"].sum()),
                "total_volume": float(grp["accumulated_volume"].sum()),
                "weighted_change_pct": _w_change(grp),
                "avg_change_pct": float(grp["change_pct"].mean()),
                "foreign_net_bn": float(grp["foreign_net_value_bn"].sum()),
                "obi": ((sb - sa) / (sb + sa)) if (sb + sa) > 0 else 0.0,
                "advancers": int(grp["price_status"].isin(["Tăng", "Trần"]).sum()),
                "decliners": int(grp["price_status"].isin(["Giảm", "Sàn"]).sum()),
            }
        )
    sector_df = pd.DataFrame(sector_rows).sort_values("total_value_bn", ascending=False).reset_index(drop=True)
    return summary, sector_df


# ---------------------------------------------------------------------------
# 2. Index Liquidity History & Intraday Pacing (vnstock Quote.history)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def fetch_index_liquidity_history(index_symbol: str = "VNINDEX", days: int = 180) -> Tuple[pd.DataFrame, Optional[str]]:
    """Fetch daily OHLCV history for a market index and compute liquidity metrics."""
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=int(days * 1.6))).strftime("%Y-%m-%d")
    try:
        q = Quote(symbol=index_symbol.upper(), source="VCI", show_log=False)
        df = q.history(start=start_date, end=end_date, interval="1D")
        if df is None or df.empty:
            return pd.DataFrame(), f"Không có dữ liệu lịch sử cho {index_symbol}."
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)

        df["change_pct"] = df["close"].pct_change() * 100.0
        df["up_day"] = df["close"] >= df["open"]
        df["vol_ma5"] = df["volume"].rolling(5, min_periods=1).mean()
        df["vol_ma20"] = df["volume"].rolling(20, min_periods=1).mean()
        df["vol_ma50"] = df["volume"].rolling(50, min_periods=1).mean()
        df["vol_ratio_ma20"] = np.where(df["vol_ma20"] > 0, df["volume"] / df["vol_ma20"], 1.0)
        df["vol_pct_rank"] = df["volume"].rolling(min(120, len(df)), min_periods=5).rank(pct=True) * 100.0

        # Trim to requested calendar/trading window roughly
        cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
        df_win = df[df["time"] >= cutoff].reset_index(drop=True)
        return (df_win if not df_win.empty else df.tail(120).reset_index(drop=True)), None
    except Exception as exc:
        return pd.DataFrame(), f"Lỗi tải lịch sử {index_symbol}: {exc}"


@st.cache_data(ttl=180, show_spinner=False)
def fetch_index_intraday_pacing(
    index_symbol: str = "VNINDEX",
    lookback_days: int = 12,
    interval: str = "5m",
) -> Tuple[pd.DataFrame, dict, Optional[str]]:
    """
    Fetch intraday bars for an index and compute cumulative volume pacing:
    Latest session vs average of previous N sessions at identical time slots.
    """
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=max(lookback_days + 8, 18))).strftime("%Y-%m-%d")
    try:
        q = Quote(symbol=index_symbol.upper(), source="VCI", show_log=False)
        df = q.history(start=start_date, end=end_date, interval=interval)
        if df is None or df.empty:
            return pd.DataFrame(), {}, f"Không có dữ liệu intraday ({interval}) cho {index_symbol}."

        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        df["time"] = pd.to_datetime(df["time"])
        df = df.sort_values("time").drop_duplicates(subset=["time"]).reset_index(drop=True)
        df["session_date"] = df["time"].dt.date
        df["hm"] = df["time"].dt.strftime("%H:%M")

        # Keep regular VN market hours 09:00 - 15:00
        df = df[(df["hm"] >= "09:00") & (df["hm"] <= "15:00")].copy()
        if df.empty:
            return pd.DataFrame(), {}, "Dữ liệu intraday rỗng trong khung giờ giao dịch."

        df["cum_vol"] = df.groupby("session_date")["volume"].cumsum()

        dates = sorted(df["session_date"].unique())
        latest_date = dates[-1]
        prev_dates = dates[:-1][-lookback_days:]

        today_df = df[df["session_date"] == latest_date][["hm", "volume", "cum_vol", "close"]].rename(
            columns={"volume": "today_vol", "cum_vol": "today_cum_vol", "close": "today_close"}
        )

        if prev_dates:
            hist_df = df[df["session_date"].isin(prev_dates)]
            hist_stats = (
                hist_df.groupby("hm")["cum_vol"]
                .agg(
                    avg_cum_vol="mean",
                    min_cum_vol="min",
                    max_cum_vol="max",
                    median_cum_vol="median",
                )
                .reset_index()
            )
            prev_one_date = prev_dates[-1]
            prev_one_df = df[df["session_date"] == prev_one_date][["hm", "cum_vol"]].rename(
                columns={"cum_vol": "prev1_cum_vol"}
            )
            pacing = hist_stats.merge(prev_one_df, on="hm", how="outer").merge(today_df, on="hm", how="outer")
        else:
            pacing = today_df.copy()
            pacing["avg_cum_vol"] = np.nan
            pacing["min_cum_vol"] = np.nan
            pacing["max_cum_vol"] = np.nan
            pacing["prev1_cum_vol"] = np.nan

        pacing = pacing.sort_values("hm").reset_index(drop=True)

        # Compute pacing metrics at the latest available bar of latest_date
        valid_today = pacing.dropna(subset=["today_cum_vol"])
        meta = {
            "latest_date": str(latest_date),
            "sessions_compared": len(prev_dates),
            "latest_hm": "",
            "today_cum_vol": 0.0,
            "avg_same_time_vol": np.nan,
            "pacing_ratio": np.nan,
            "projected_eod_vol": np.nan,
            "avg_eod_vol": float(pacing["avg_cum_vol"].dropna().iloc[-1]) if pacing["avg_cum_vol"].notna().any() else np.nan,
        }
        if not valid_today.empty:
            last_row = valid_today.iloc[-1]
            meta["latest_hm"] = str(last_row["hm"])
            meta["today_cum_vol"] = float(last_row["today_cum_vol"])
            if pd.notna(last_row.get("avg_cum_vol")) and float(last_row["avg_cum_vol"]) > 0:
                ratio = float(last_row["today_cum_vol"]) / float(last_row["avg_cum_vol"])
                meta["avg_same_time_vol"] = float(last_row["avg_cum_vol"])
                meta["pacing_ratio"] = ratio
                if pd.notna(meta["avg_eod_vol"]):
                    meta["projected_eod_vol"] = meta["avg_eod_vol"] * ratio

        return pacing, meta, None
    except Exception as exc:
        return pd.DataFrame(), {}, f"Lỗi tải pacing intraday {index_symbol}: {exc}"


# ---------------------------------------------------------------------------
# 3. Advanced Intraday Volume Profile, Value Area (VAH/VAL), CVD & Whale Flow
# ---------------------------------------------------------------------------

@st.cache_data(ttl=120, show_spinner=False)
def fetch_symbol_intraday_raw(symbol: str, page_size: int = 15000) -> Tuple[pd.DataFrame, Optional[str]]:
    """Fetch raw intraday tick data from vnstock VCI for a single stock."""
    sym = symbol.upper().strip()
    try:
        q = Quote(symbol=sym, source="VCI", show_log=False)
        df = q.intraday(page_size=page_size)
        if df is None or df.empty:
            return pd.DataFrame(), f"Chưa có dữ liệu khớp lệnh intraday cho mã {sym} (có thể ngoài giờ hoặc API giới hạn)."

        out = df.copy()
        out.columns = [c.lower() for c in out.columns]
        out["time"] = pd.to_datetime(out["time"])
        out["price"] = _prices_to_k_vnd(out["price"])
        out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0)
        if "match_type" not in out.columns:
            out["match_type"] = "other"
        out["cat"] = out["match_type"].apply(_normalize_match_category)
        out["trade_date"] = out["time"].dt.date
        out = out.sort_values("time").reset_index(drop=True)
        return out, None
    except Exception as exc:
        return pd.DataFrame(), f"Lỗi tải intraday mã {sym}: {exc}"


def _enrich_profile_df(profile: pd.DataFrame, value_area_pct: float = 0.70) -> Tuple[pd.DataFrame, dict]:
    """
    Shared enrichment for any price-level DataFrame containing:
      price, buy_volume, sell_volume, other_volume, total_volume,
      buy_trade_count, sell_trade_count, other_trade_count, trade_count,
      buy_value_vnd, sell_value_vnd, other_value_vnd, total_value_vnd.
    Computes money units, Delta, Imbalance flags, Avg order size, POC & Value Area (VAH/VAL).
    """
    out = profile.copy().sort_values("price", ascending=True).reset_index(drop=True)
    for col in [
        "buy_volume", "sell_volume", "other_volume", "total_volume",
        "buy_trade_count", "sell_trade_count", "other_trade_count", "trade_count",
        "buy_value_vnd", "sell_value_vnd", "other_value_vnd", "total_value_vnd",
    ]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    # Ensure total_volume & total_value_vnd consistency
    sum_vol = out["buy_volume"] + out["sell_volume"] + out["other_volume"]
    out["total_volume"] = np.where(out["total_volume"] > 0, out["total_volume"], sum_vol)
    price_vnd = out["price"] * 1000.0
    out["buy_value_vnd"] = np.where(out["buy_value_vnd"] > 0, out["buy_value_vnd"], price_vnd * out["buy_volume"])
    out["sell_value_vnd"] = np.where(out["sell_value_vnd"] > 0, out["sell_value_vnd"], price_vnd * out["sell_volume"])
    out["other_value_vnd"] = np.where(out["other_value_vnd"] > 0, out["other_value_vnd"], price_vnd * out["other_volume"])
    sum_val = out["buy_value_vnd"] + out["sell_value_vnd"] + out["other_value_vnd"]
    out["total_value_vnd"] = np.where(out["total_value_vnd"] > 0, out["total_value_vnd"], sum_val)

    sum_cnt = out["buy_trade_count"] + out["sell_trade_count"] + out["other_trade_count"]
    out["trade_count"] = np.where(out["trade_count"] > 0, out["trade_count"], sum_cnt)

    # Unit views (tỷ VNĐ & triệu VNĐ)
    out["buy_value_bn"] = out["buy_value_vnd"] / 1e9
    out["sell_value_bn"] = out["sell_value_vnd"] / 1e9
    out["other_value_bn"] = out["other_value_vnd"] / 1e9
    out["value_bn"] = out["total_value_vnd"] / 1e9
    out["delta_value_vnd"] = out["buy_value_vnd"] - out["sell_value_vnd"]
    out["delta_value_bn"] = out["delta_value_vnd"] / 1e9

    out["buy_value_tr"] = out["buy_value_vnd"] / 1e6
    out["sell_value_tr"] = out["sell_value_vnd"] / 1e6
    out["other_value_tr"] = out["other_value_vnd"] / 1e6
    out["total_value_tr"] = out["total_value_vnd"] / 1e6
    out["delta_value_tr"] = out["delta_value_vnd"] / 1e6

    # Average order value (triệu VNĐ / lệnh) — helps spot whale vs retail levels
    out["avg_buy_order_tr"] = np.where(out["buy_trade_count"] > 0, out["buy_value_tr"] / out["buy_trade_count"], 0.0)
    out["avg_sell_order_tr"] = np.where(out["sell_trade_count"] > 0, out["sell_value_tr"] / out["sell_trade_count"], 0.0)
    out["avg_order_tr"] = np.where(out["trade_count"] > 0, out["total_value_tr"] / out["trade_count"], 0.0)

    total_vol = float(out["total_volume"].sum())
    total_val_vnd = float(out["total_value_vnd"].sum())
    out["delta"] = out["buy_volume"] - out["sell_volume"]
    out["delta_pct"] = np.where(out["total_volume"] > 0, out["delta"] / out["total_volume"] * 100.0, 0.0)
    out["ratio_pct"] = (out["total_volume"] / total_vol * 100.0) if total_vol > 0 else 0.0
    out["value_ratio_pct"] = (out["total_value_vnd"] / total_val_vnd * 100.0) if total_val_vnd > 0 else 0.0
    out["delta_orders"] = out["buy_trade_count"] - out["sell_trade_count"]

    def _imb_flag(r):
        bv, sv, tv = r["buy_volume"], r["sell_volume"], r["total_volume"]
        if tv <= 0 or (bv + sv) <= 0:
            return "Cân bằng"
        if bv >= 1.8 * max(sv, 1.0) and bv / tv >= 0.55:
            return "Mua chủ động mạnh"
        if sv >= 1.8 * max(bv, 1.0) and sv / tv >= 0.55:
            return "Bán chủ động mạnh"
        return "Cân bằng"

    out["imbalance_flag"] = out.apply(_imb_flag, axis=1)

    # Classic Value Area expansion around POC (by total volume)
    poc_idx = int(out["total_volume"].idxmax())
    poc_price = float(out.loc[poc_idx, "price"])
    poc_vol = float(out.loc[poc_idx, "total_volume"])
    poc_val_bn = float(out.loc[poc_idx, "value_bn"])

    target_vol = total_vol * float(value_area_pct)
    in_va = {poc_idx}
    va_vol = poc_vol
    lo_idx = poc_idx - 1
    hi_idx = poc_idx + 1
    n_levels = len(out)

    while va_vol < target_vol and (lo_idx >= 0 or hi_idx < n_levels):
        lo_vol = float(out.loc[lo_idx, "total_volume"]) if lo_idx >= 0 else -1.0
        hi_vol = float(out.loc[hi_idx, "total_volume"]) if hi_idx < n_levels else -1.0
        if hi_vol >= lo_vol:
            in_va.add(hi_idx)
            va_vol += max(hi_vol, 0.0)
            hi_idx += 1
        else:
            in_va.add(lo_idx)
            va_vol += max(lo_vol, 0.0)
            lo_idx -= 1

    out["is_poc"] = out.index == poc_idx
    out["in_value_area"] = out.index.isin(in_va)

    va_prices = out.loc[out["in_value_area"], "price"]
    val_price = float(va_prices.min())
    vah_price = float(va_prices.max())

    total_buy = float(out["buy_volume"].sum())
    total_sell = float(out["sell_volume"].sum())
    total_other = float(out["other_volume"].sum())
    total_buy_vnd = float(out["buy_value_vnd"].sum())
    total_sell_vnd = float(out["sell_value_vnd"].sum())
    total_other_vnd = float(out["other_value_vnd"].sum())
    total_buy_cnt = int(out["buy_trade_count"].sum())
    total_sell_cnt = int(out["sell_trade_count"].sum())
    total_other_cnt = int(out["other_trade_count"].sum())
    total_cnt = int(out["trade_count"].sum())

    vwap_calc = (total_val_vnd / (total_vol * 1000.0)) if total_vol > 0 else poc_price

    stats = {
        "poc_price": poc_price,
        "poc_volume": poc_vol,
        "poc_value_bn": poc_val_bn,
        "vah": vah_price,
        "val": val_price,
        "va_pct_actual": (va_vol / total_vol * 100.0) if total_vol > 0 else 0.0,
        "total_volume": total_vol,
        "total_value_vnd": total_val_vnd,
        "total_value_bn": total_val_vnd / 1e9,
        "buy_volume": total_buy,
        "sell_volume": total_sell,
        "other_volume": total_other,
        "buy_value_vnd": total_buy_vnd,
        "sell_value_vnd": total_sell_vnd,
        "other_value_vnd": total_other_vnd,
        "buy_value_bn": total_buy_vnd / 1e9,
        "sell_value_bn": total_sell_vnd / 1e9,
        "other_value_bn": total_other_vnd / 1e9,
        "net_delta_value_bn": (total_buy_vnd - total_sell_vnd) / 1e9,
        "buy_value_pct": (total_buy_vnd / total_val_vnd * 100.0) if total_val_vnd > 0 else 0.0,
        "sell_value_pct": (total_sell_vnd / total_val_vnd * 100.0) if total_val_vnd > 0 else 0.0,
        "buy_pct": (total_buy / total_vol * 100.0) if total_vol > 0 else 0.0,
        "sell_pct": (total_sell / total_vol * 100.0) if total_vol > 0 else 0.0,
        "net_delta": total_buy - total_sell,
        "delta_pct": ((total_buy - total_sell) / total_vol * 100.0) if total_vol > 0 else 0.0,
        "trade_count": total_cnt,
        "buy_trade_count": total_buy_cnt,
        "sell_trade_count": total_sell_cnt,
        "other_trade_count": total_other_cnt,
        "avg_buy_order_tr": (total_buy_vnd / 1e6 / total_buy_cnt) if total_buy_cnt > 0 else 0.0,
        "avg_sell_order_tr": (total_sell_vnd / 1e6 / total_sell_cnt) if total_sell_cnt > 0 else 0.0,
        "vwap": float(vwap_calc),
        "n_price_levels": int(len(out)),
    }
    return out, stats


def compute_volume_profile_metrics(
    raw_df: pd.DataFrame,
    bin_step: float = 0.0,
    value_area_pct: float = 0.70,
    resample_rule: str = "5min",
    whale_percentile: float = 95.0,
    whale_min_vol: float = 0.0,
    latest_session_only: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Computes:
      - profile_df: aggregated volume + money + order-count profile per price level
      - flow_df: intraday resampled price + VWAP + Volume/Delta + CVD
      - whale_df: detected large-order trades
      - summary: KPI summary dict
    """
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}

    df = raw_df.copy()
    if "cat" not in df.columns:
        df["cat"] = df["match_type"].apply(_normalize_match_category) if "match_type" in df.columns else "other"
    if "trade_date" not in df.columns:
        df["trade_date"] = pd.to_datetime(df["time"]).dt.date

    dates_sorted = sorted(df["trade_date"].dropna().unique())
    if latest_session_only and dates_sorted:
        df = df[df["trade_date"] == dates_sorted[-1]].copy()
        dates_used = [dates_sorted[-1]]
    else:
        dates_used = dates_sorted

    df = df[(df["volume"] > 0) & (df["price"] > 0)].sort_values("time").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}

    df["buy_vol"] = np.where(df["cat"] == "buy", df["volume"], 0.0)
    df["sell_vol"] = np.where(df["cat"] == "sell", df["volume"], 0.0)
    df["other_vol"] = np.where(df["cat"] == "other", df["volume"], 0.0)
    df["buy_cnt"] = np.where(df["cat"] == "buy", 1, 0)
    df["sell_cnt"] = np.where(df["cat"] == "sell", 1, 0)
    df["other_cnt"] = np.where(df["cat"] == "other", 1, 0)
    df["value_vnd"] = df["price"] * 1000.0 * df["volume"]
    df["buy_val_vnd"] = np.where(df["cat"] == "buy", df["value_vnd"], 0.0)
    df["sell_val_vnd"] = np.where(df["cat"] == "sell", df["value_vnd"], 0.0)
    df["other_val_vnd"] = np.where(df["cat"] == "other", df["value_vnd"], 0.0)

    # Price binning (0 = exact tick price)
    if bin_step and bin_step > 0:
        df["price_bin"] = (np.round(df["price"] / bin_step) * bin_step).round(3)
    else:
        df["price_bin"] = df["price"].round(3)

    profile_raw = (
        df.groupby("price_bin", as_index=False)
        .agg(
            buy_volume=("buy_vol", "sum"),
            sell_volume=("sell_vol", "sum"),
            other_volume=("other_vol", "sum"),
            total_volume=("volume", "sum"),
            buy_trade_count=("buy_cnt", "sum"),
            sell_trade_count=("sell_cnt", "sum"),
            other_trade_count=("other_cnt", "sum"),
            trade_count=("volume", "count"),
            buy_value_vnd=("buy_val_vnd", "sum"),
            sell_value_vnd=("sell_val_vnd", "sum"),
            other_value_vnd=("other_val_vnd", "sum"),
            total_value_vnd=("value_vnd", "sum"),
        )
        .rename(columns={"price_bin": "price"})
    )

    profile, summary = _enrich_profile_df(profile_raw, value_area_pct=value_area_pct)

    # Cumulative VWAP & CVD tick-level -> resampled bar flow
    df["cum_vol"] = df["volume"].cumsum()
    df["cum_val_vnd"] = df["value_vnd"].cumsum()
    df["vwap"] = np.where(df["cum_vol"] > 0, df["cum_val_vnd"] / (df["cum_vol"] * 1000.0), df["price"])
    df["tick_delta"] = df["buy_vol"] - df["sell_vol"]
    df["cum_delta"] = df["tick_delta"].cumsum()

    flow_df = (
        df.set_index("time")
        .resample(resample_rule)
        .agg(
            price_open=("price", "first"),
            price_high=("price", "max"),
            price_low=("price", "min"),
            price_close=("price", "last"),
            buy_volume=("buy_vol", "sum"),
            sell_volume=("sell_vol", "sum"),
            other_volume=("other_vol", "sum"),
            total_volume=("volume", "sum"),
            buy_value_bn=("buy_val_vnd", lambda s: s.sum() / 1e9),
            sell_value_bn=("sell_val_vnd", lambda s: s.sum() / 1e9),
            buy_orders=("buy_cnt", "sum"),
            sell_orders=("sell_cnt", "sum"),
            delta=("tick_delta", "sum"),
            cum_volume=("cum_vol", "last"),
            cum_delta=("cum_delta", "last"),
            vwap=("vwap", "last"),
            trade_count=("volume", "count"),
        )
        .dropna(subset=["total_volume"])
        .reset_index()
    )
    flow_df = flow_df[flow_df["total_volume"] > 0].reset_index(drop=True)

    # Whale / Large trade detection
    pct_thresh = float(np.percentile(df["volume"], whale_percentile)) if len(df) >= 10 else float(df["volume"].max())
    whale_thresh = max(pct_thresh, float(whale_min_vol))
    whale_df = df[df["volume"] >= whale_thresh].copy()
    whale_df = whale_df.sort_values("time", ascending=False).reset_index(drop=True)
    whale_df["value_tr_vnd"] = whale_df["value_vnd"] / 1e6

    date_str_first = str(dates_used[0])
    date_str_last = str(dates_used[-1])
    summary.update(
        {
            "trade_date": date_str_last,
            "date_range_label": date_str_last if date_str_first == date_str_last else f"{date_str_first} → {date_str_last}",
            "sessions_included": len(dates_used),
            "order_count_source": "exact",
            "first_time": df["time"].iloc[0].strftime("%H:%M:%S"),
            "last_time": df["time"].iloc[-1].strftime("%H:%M:%S"),
            "last_price": float(df["price"].iloc[-1]),
            "avg_trade_size": float(df["volume"].mean()),
            "whale_threshold": whale_thresh,
            "whale_count": int(len(whale_df)),
            "whale_buy_vol": float(whale_df.loc[whale_df["cat"] == "buy", "volume"].sum()) if not whale_df.empty else 0.0,
            "whale_sell_vol": float(whale_df.loc[whale_df["cat"] == "sell", "volume"].sum()) if not whale_df.empty else 0.0,
            "whale_buy_val_bn": float(whale_df.loc[whale_df["cat"] == "buy", "value_vnd"].sum() / 1e9) if not whale_df.empty else 0.0,
            "whale_sell_val_bn": float(whale_df.loc[whale_df["cat"] == "sell", "value_vnd"].sum() / 1e9) if not whale_df.empty else 0.0,
        }
    )

    return profile, flow_df, whale_df, summary


def build_session_breakdown_from_raw(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-session buy/sell money, volume, and order counts from raw tick data."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    if "cat" not in df.columns:
        df["cat"] = df["match_type"].apply(_normalize_match_category) if "match_type" in df.columns else "other"
    if "trade_date" not in df.columns:
        df["trade_date"] = pd.to_datetime(df["time"]).dt.date
    df["value_vnd"] = df["price"] * 1000.0 * df["volume"]
    df["buy_vol"] = np.where(df["cat"] == "buy", df["volume"], 0.0)
    df["sell_vol"] = np.where(df["cat"] == "sell", df["volume"], 0.0)
    df["other_vol"] = np.where(df["cat"] == "other", df["volume"], 0.0)
    df["buy_val_vnd"] = np.where(df["cat"] == "buy", df["value_vnd"], 0.0)
    df["sell_val_vnd"] = np.where(df["cat"] == "sell", df["value_vnd"], 0.0)
    df["other_val_vnd"] = np.where(df["cat"] == "other", df["value_vnd"], 0.0)
    df["buy_cnt"] = np.where(df["cat"] == "buy", 1, 0)
    df["sell_cnt"] = np.where(df["cat"] == "sell", 1, 0)
    df["other_cnt"] = np.where(df["cat"] == "other", 1, 0)

    grp = (
        df.groupby("trade_date", as_index=False)
        .agg(
            buy_volume=("buy_vol", "sum"),
            sell_volume=("sell_vol", "sum"),
            other_volume=("other_vol", "sum"),
            total_volume=("volume", "sum"),
            buy_value_bn=("buy_val_vnd", lambda s: s.sum() / 1e9),
            sell_value_bn=("sell_val_vnd", lambda s: s.sum() / 1e9),
            other_value_bn=("other_val_vnd", lambda s: s.sum() / 1e9),
            total_value_bn=("value_vnd", lambda s: s.sum() / 1e9),
            buy_trade_count=("buy_cnt", "sum"),
            sell_trade_count=("sell_cnt", "sum"),
            other_trade_count=("other_cnt", "sum"),
            trade_count=("volume", "count"),
        )
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    grp["trade_date"] = grp["trade_date"].astype(str)
    grp["net_value_bn"] = grp["buy_value_bn"] - grp["sell_value_bn"]
    grp["net_volume"] = grp["buy_volume"] - grp["sell_volume"]
    grp["net_orders"] = grp["buy_trade_count"] - grp["sell_trade_count"]
    return grp


# ---------------------------------------------------------------------------
# 4. Optional MySQL Integration (graceful fallback if offline)
# ---------------------------------------------------------------------------

def get_default_mysql_config() -> dict:
    try:
        from database import DEFAULT_CONFIG
        return DEFAULT_CONFIG.copy()
    except Exception:
        return {"host": "localhost", "port": 3306, "user": "root", "password": "", "database": "vnstock_db"}


def check_mysql_status(mysql_config: dict) -> Tuple[bool, str]:
    try:
        from database import test_connection
        return test_connection(mysql_config)
    except Exception as exc:
        return False, f"MySQL module unavailable: {exc}"


def save_profile_to_mysql(
    symbol: str,
    trade_date,
    profile_df: pd.DataFrame,
    raw_df: Optional[pd.DataFrame],
    mysql_config: dict,
) -> Tuple[bool, str]:
    try:
        from database import save_price_depth_to_mysql
        return save_price_depth_to_mysql(symbol, trade_date, profile_df, raw_df, config=mysql_config)
    except Exception as exc:
        return False, f"Không thể lưu MySQL: {exc}"


def get_available_periods_mysql(symbol: str, mysql_config: dict) -> dict:
    """Returns sorted available trade dates, ISO weeks (YYYY-Wxx), and months (YYYY-MM) from MySQL."""
    result = {"dates": [], "weeks": [], "months": []}
    try:
        from sqlalchemy import text
        from database import get_engine

        engine = get_engine(mysql_config)
        sym = symbol.upper().strip()
        q = text(
            """
            SELECT DISTINCT trade_date FROM (
                SELECT trade_date FROM price_depth_summary WHERE symbol = :symbol
                UNION
                SELECT trade_date FROM intraday_trades WHERE symbol = :symbol
            ) t
            ORDER BY trade_date DESC
            """
        )
        df = pd.read_sql(q, con=engine, params={"symbol": sym})
        if df.empty:
            return result
        dts = pd.to_datetime(df["trade_date"])
        result["dates"] = sorted(dts.dt.strftime("%Y-%m-%d").unique().tolist(), reverse=True)
        weeks = sorted(
            {f"{d.isocalendar().year}-W{d.isocalendar().week:02d}" for d in dts},
            reverse=True,
        )
        months = sorted(dts.dt.strftime("%Y-%m").unique().tolist(), reverse=True)
        result["weeks"] = weeks
        result["months"] = months
        return result
    except Exception:
        return result


def load_period_price_depth(
    symbol: str,
    start_date: str,
    end_date: str,
    mysql_config: dict,
    live_raw_df: Optional[pd.DataFrame] = None,
    bin_step: float = 0.0,
    value_area_pct: float = 0.70,
    resample_rule: str = "5min",
    whale_percentile: float = 95.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, pd.DataFrame, str]:
    """
    Aggregates buy/sell money, volume, and order counts at each price level across
    any date range (single day, week, month, custom range).
    Priority per trade_date:
      1. live_raw_df (exact ticks, order counts, and money values)
      2. MySQL intraday_trades (exact ticks, order counts, and money values)
      3. MySQL price_depth_summary (uses per-side order counts if stored; otherwise total only)
    Returns (profile_df, flow_df, whale_df, summary, session_breakdown_df, status_note).
    """
    sym = symbol.upper().strip()
    start_d = pd.to_datetime(start_date).date()
    end_d = pd.to_datetime(end_date).date()

    live_filtered = pd.DataFrame()
    live_dates = set()
    if live_raw_df is not None and not live_raw_df.empty:
        lv = live_raw_df.copy()
        if "trade_date" not in lv.columns:
            lv["trade_date"] = pd.to_datetime(lv["time"]).dt.date
        live_filtered = lv[(lv["trade_date"] >= start_d) & (lv["trade_date"] <= end_d)].copy()
        live_dates = set(live_filtered["trade_date"].unique())

    db_ticks = pd.DataFrame()
    db_sum = pd.DataFrame()
    mysql_err = None
    try:
        from sqlalchemy import text
        from database import get_engine

        engine = get_engine(mysql_config)
        q_ticks = text(
            """
            SELECT trade_time AS time, trade_date, price, volume, match_type
            FROM intraday_trades
            WHERE symbol = :symbol AND trade_date BETWEEN :start_d AND :end_d
            ORDER BY trade_time ASC
            """
        )
        db_ticks = pd.read_sql(
            q_ticks,
            con=engine,
            params={"symbol": sym, "start_d": str(start_d), "end_d": str(end_d)},
        )
        if not db_ticks.empty:
            db_ticks["time"] = pd.to_datetime(db_ticks["time"])
            db_ticks["trade_date"] = pd.to_datetime(db_ticks["trade_date"]).dt.date
            db_ticks["price"] = _prices_to_k_vnd(db_ticks["price"])
            db_ticks["volume"] = pd.to_numeric(db_ticks["volume"], errors="coerce").fillna(0.0)
            db_ticks["cat"] = db_ticks["match_type"].apply(_normalize_match_category)
            # Deduplicate any date already covered by fresh live data
            if live_dates:
                db_ticks = db_ticks[~db_ticks["trade_date"].isin(live_dates)]

        covered_dates = live_dates | (set(db_ticks["trade_date"].unique()) if not db_ticks.empty else set())

        # Fetch summary rows for any dates missing raw ticks
        q_sum = text("SELECT * FROM price_depth_summary WHERE symbol = :symbol AND trade_date BETWEEN :start_d AND :end_d")
        db_sum_all = pd.read_sql(
            q_sum,
            con=engine,
            params={"symbol": sym, "start_d": str(start_d), "end_d": str(end_d)},
        )
        if not db_sum_all.empty:
            db_sum_all["trade_date"] = pd.to_datetime(db_sum_all["trade_date"]).dt.date
            db_sum = db_sum_all[~db_sum_all["trade_date"].isin(covered_dates)].copy()
    except Exception as exc:
        mysql_err = str(exc)

    # Combine raw ticks (live + DB)
    tick_parts = [p for p in [db_ticks, live_filtered] if p is not None and not p.empty]
    combined_ticks = pd.concat(tick_parts, ignore_index=True) if tick_parts else pd.DataFrame()
    if not combined_ticks.empty:
        combined_ticks = combined_ticks.sort_values("time").reset_index(drop=True)

    # If everything is exact ticks (ideal path)
    if not combined_ticks.empty and db_sum.empty:
        prof, flow, whales, summ = compute_volume_profile_metrics(
            combined_ticks,
            bin_step=bin_step,
            value_area_pct=value_area_pct,
            resample_rule=resample_rule,
            whale_percentile=whale_percentile,
            latest_session_only=False,
        )
        breakdown = build_session_breakdown_from_raw(combined_ticks)
        src_note = (
            f"Chính xác từng lệnh khớp (tick thực tế): {summ.get('sessions_included', 0)} phiên "
            f"({summ.get('date_range_label', '')})."
        )
        if live_dates and not db_ticks.empty:
            src_note += " Kết hợp Live vnstock + MySQL `intraday_trades`."
        elif live_dates:
            src_note += " Nguồn: Live vnstock."
        else:
            src_note += " Nguồn: MySQL `intraday_trades`."
        return prof, flow, whales, summ, breakdown, src_note

    # If only summary table exists, or mixed (ticks + summary)
    if combined_ticks.empty and db_sum.empty:
        msg = f"Không có dữ liệu khớp lệnh cho {sym} trong khoảng {start_d} → {end_d}."
        if mysql_err:
            msg += " (MySQL chưa bật/chưa kết nối — chỉ hiển thị được phiên Live hiện tại nếu trong khoảng ngày.)"
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}, pd.DataFrame(), msg

    profile_parts = []
    breakdown_parts = []
    flow_df = pd.DataFrame()
    whale_df = pd.DataFrame()
    order_source = "exact"
    dates_all = set()

    if not combined_ticks.empty:
        t_df = combined_ticks.copy()
        t_df["buy_vol"] = np.where(t_df["cat"] == "buy", t_df["volume"], 0.0)
        t_df["sell_vol"] = np.where(t_df["cat"] == "sell", t_df["volume"], 0.0)
        t_df["other_vol"] = np.where(t_df["cat"] == "other", t_df["volume"], 0.0)
        t_df["buy_cnt"] = np.where(t_df["cat"] == "buy", 1, 0)
        t_df["sell_cnt"] = np.where(t_df["cat"] == "sell", 1, 0)
        t_df["other_cnt"] = np.where(t_df["cat"] == "other", 1, 0)
        t_df["value_vnd"] = t_df["price"] * 1000.0 * t_df["volume"]
        t_df["buy_val_vnd"] = np.where(t_df["cat"] == "buy", t_df["value_vnd"], 0.0)
        t_df["sell_val_vnd"] = np.where(t_df["cat"] == "sell", t_df["value_vnd"], 0.0)
        t_df["other_val_vnd"] = np.where(t_df["cat"] == "other", t_df["value_vnd"], 0.0)
        t_df["price_bin"] = (np.round(t_df["price"] / bin_step) * bin_step).round(3) if (bin_step and bin_step > 0) else t_df["price"].round(3)
        dates_all |= set(t_df["trade_date"].unique())

        p_tick = (
            t_df.groupby("price_bin", as_index=False)
            .agg(
                buy_volume=("buy_vol", "sum"),
                sell_volume=("sell_vol", "sum"),
                other_volume=("other_vol", "sum"),
                total_volume=("volume", "sum"),
                buy_trade_count=("buy_cnt", "sum"),
                sell_trade_count=("sell_cnt", "sum"),
                other_trade_count=("other_cnt", "sum"),
                trade_count=("volume", "count"),
                buy_value_vnd=("buy_val_vnd", "sum"),
                sell_value_vnd=("sell_val_vnd", "sum"),
                other_value_vnd=("other_val_vnd", "sum"),
                total_value_vnd=("value_vnd", "sum"),
            )
            .rename(columns={"price_bin": "price"})
        )
        profile_parts.append(p_tick)
        breakdown_parts.append(build_session_breakdown_from_raw(t_df))
        _, flow_df, whale_df, _ = compute_volume_profile_metrics(
            t_df,
            bin_step=bin_step,
            value_area_pct=value_area_pct,
            resample_rule=resample_rule,
            whale_percentile=whale_percentile,
            latest_session_only=True,
        )

    if not db_sum.empty:
        s_df = db_sum.copy()
        s_df["price"] = _prices_to_k_vnd(s_df["price"])
        dates_all |= set(s_df["trade_date"].unique())
        has_side_counts = all(c in s_df.columns for c in ["buy_trade_count", "sell_trade_count", "other_trade_count"])
        if not has_side_counts or (
            s_df["buy_trade_count"].fillna(0).sum() == 0
            and s_df["sell_trade_count"].fillna(0).sum() == 0
            and s_df["trade_count"].fillna(0).sum() > 0
        ):
            order_source = "partial_legacy" if not combined_ticks.empty else "summary_total_only"
            for c in ["buy_trade_count", "sell_trade_count", "other_trade_count"]:
                if c not in s_df.columns:
                    s_df[c] = 0
        p_vnd = s_df["price"] * 1000.0
        for side in ["buy", "sell", "other", "total"]:
            vc = f"{side}_value_vnd"
            vol_c = f"{side}_volume"
            if vc not in s_df.columns:
                s_df[vc] = p_vnd * s_df[vol_c].fillna(0.0)
            else:
                s_df[vc] = np.where(s_df[vc].fillna(0) > 0, s_df[vc], p_vnd * s_df[vol_c].fillna(0.0))

        s_df["price_bin"] = (np.round(s_df["price"] / bin_step) * bin_step).round(3) if (bin_step and bin_step > 0) else s_df["price"].round(3)
        p_sum = (
            s_df.groupby("price_bin", as_index=False)
            .agg(
                buy_volume=("buy_volume", "sum"),
                sell_volume=("sell_volume", "sum"),
                other_volume=("other_volume", "sum"),
                total_volume=("total_volume", "sum"),
                buy_trade_count=("buy_trade_count", "sum"),
                sell_trade_count=("sell_trade_count", "sum"),
                other_trade_count=("other_trade_count", "sum"),
                trade_count=("trade_count", "sum"),
                buy_value_vnd=("buy_value_vnd", "sum"),
                sell_value_vnd=("sell_value_vnd", "sum"),
                other_value_vnd=("other_value_vnd", "sum"),
                total_value_vnd=("total_value_vnd", "sum"),
            )
            .rename(columns={"price_bin": "price"})
        )
        profile_parts.append(p_sum)

        b_sum = (
            s_df.groupby("trade_date", as_index=False)
            .agg(
                buy_volume=("buy_volume", "sum"),
                sell_volume=("sell_volume", "sum"),
                other_volume=("other_volume", "sum"),
                total_volume=("total_volume", "sum"),
                buy_value_bn=("buy_value_vnd", lambda s: s.sum() / 1e9),
                sell_value_bn=("sell_value_vnd", lambda s: s.sum() / 1e9),
                other_value_bn=("other_value_vnd", lambda s: s.sum() / 1e9),
                total_value_bn=("total_value_vnd", lambda s: s.sum() / 1e9),
                buy_trade_count=("buy_trade_count", "sum"),
                sell_trade_count=("sell_trade_count", "sum"),
                other_trade_count=("other_trade_count", "sum"),
                trade_count=("trade_count", "sum"),
            )
        )
        b_sum["trade_date"] = b_sum["trade_date"].astype(str)
        b_sum["net_value_bn"] = b_sum["buy_value_bn"] - b_sum["sell_value_bn"]
        b_sum["net_volume"] = b_sum["buy_volume"] - b_sum["sell_volume"]
        b_sum["net_orders"] = b_sum["buy_trade_count"] - b_sum["sell_trade_count"]
        breakdown_parts.append(b_sum)

    merged_raw = (
        pd.concat(profile_parts, ignore_index=True)
        .groupby("price", as_index=False)
        .sum(numeric_only=True)
    )
    profile_df, summary = _enrich_profile_df(merged_raw, value_area_pct=value_area_pct)
    breakdown_df = (
        pd.concat(breakdown_parts, ignore_index=True)
        .sort_values("trade_date")
        .reset_index(drop=True)
        if breakdown_parts
        else pd.DataFrame()
    )
    dates_sorted = sorted(dates_all)
    summary["trade_date"] = str(dates_sorted[-1])
    summary["date_range_label"] = (
        str(dates_sorted[0]) if len(dates_sorted) == 1 else f"{dates_sorted[0]} → {dates_sorted[-1]}"
    )
    summary["sessions_included"] = len(dates_sorted)
    summary["order_count_source"] = order_source

    if order_source == "exact":
        note = f"Tổng hợp {len(dates_sorted)} phiên ({summary['date_range_label']}) — đầy đủ số tiền & số lệnh 2 bên Mua/Bán."
    else:
        note = (
            f"Tổng hợp {len(dates_sorted)} phiên ({summary['date_range_label']}). "
            "Lưu ý: một số phiên cũ trong `price_depth_summary` chỉ có tổng số lệnh (chưa tách Mua/Bán) — "
            "hãy đồng bộ lại từ phiên mới để lưu đầy đủ `buy_trade_count`/`sell_trade_count`."
        )
    return profile_df, flow_df, whale_df, summary, breakdown_df, note


@st.cache_data(ttl=300, show_spinner=False)
def fetch_symbol_period_liquidity_history(
    symbol: str,
    period_type: str = "1D",
    days: int = 365,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Fetches historical OHLCV for a stock and aggregates liquidity by Day (1D), Week (1W), or Month (1M).
    Clearly labeled as OHLCV-based estimate (works even without MySQL saved ticks!).
    """
    sym = symbol.upper().strip()
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=int(days * 1.4))).strftime("%Y-%m-%d")
    try:
        q = Quote(symbol=sym, source="VCI", show_log=False)
        df = q.history(start=start_date, end=end_date, interval="1D")
        if df is None or df.empty:
            return pd.DataFrame(), f"Không có dữ liệu lịch sử cho {sym}."

        d = df.copy()
        d.columns = [c.lower() for c in d.columns]
        d["time"] = pd.to_datetime(d["time"])
        for col in ["open", "high", "low", "close"]:
            d[col] = _prices_to_k_vnd(d[col])
        d["volume"] = pd.to_numeric(d["volume"], errors="coerce").fillna(0.0)
        d = d.sort_values("time").drop_duplicates("time").reset_index(drop=True)

        # Typical price × volume estimate of value traded (billion VND)
        typical_p = (d["high"] + d["low"] + d["close"]) / 3.0
        d["est_value_bn"] = typical_p * 1000.0 * d["volume"] / 1e9
        d["up_day"] = d["close"] >= d["open"]
        # Split est value into green-day vs red-day for period summary
        d["up_val_bn"] = np.where(d["up_day"], d["est_value_bn"], 0.0)
        d["down_val_bn"] = np.where(~d["up_day"], d["est_value_bn"], 0.0)

        cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
        d = d[d["time"] >= cutoff].copy()
        if d.empty:
            return pd.DataFrame(), f"Không có dữ liệu lịch sử trong {days} ngày gần nhất cho {sym}."

        if period_type == "1W":
            d["period_key"] = d["time"].dt.to_period("W-SUN").apply(lambda p: p.start_time)
            ma_win = 10
            label_fmt = "%d/%m/%y"
        elif period_type == "1M":
            d["period_key"] = d["time"].dt.to_period("M").apply(lambda p: p.start_time)
            ma_win = 6
            label_fmt = "%m/%Y"
        else:
            d["period_key"] = d["time"]
            ma_win = 20
            label_fmt = "%d/%m"

        agg = (
            d.groupby("period_key", as_index=False)
            .agg(
                open=("open", "first"),
                high=("high", "max"),
                low=("low", "min"),
                close=("close", "last"),
                volume=("volume", "sum"),
                est_value_bn=("est_value_bn", "sum"),
                up_val_bn=("up_val_bn", "sum"),
                down_val_bn=("down_val_bn", "sum"),
                sessions=("time", "count"),
            )
            .sort_values("period_key")
            .reset_index(drop=True)
        )
        agg["label"] = agg["period_key"].dt.strftime(label_fmt)
        agg["change_pct"] = agg["close"].pct_change() * 100.0
        agg["up_period"] = agg["close"] >= agg["open"]
        agg["val_ma"] = agg["est_value_bn"].rolling(ma_win, min_periods=1).mean()
        agg["val_ratio_ma"] = np.where(agg["val_ma"] > 0, agg["est_value_bn"] / agg["val_ma"], 1.0)
        agg["ma_window"] = ma_win
        return agg, None
    except Exception as exc:
        return pd.DataFrame(), f"Lỗi tải lịch sử thanh khoản {sym}: {exc}"


def load_latest_profile_from_mysql(symbol: str, mysql_config: dict) -> pd.DataFrame:
    """Load latest saved price depth summary from MySQL and normalize columns."""
    try:
        from database import get_price_depth_from_mysql
        df = get_price_depth_from_mysql(symbol, config=mysql_config)
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        out["price"] = _prices_to_k_vnd(out["price"])
        out, _ = _enrich_profile_df(out)
        if "trade_date" in df.columns:
            out["trade_date"] = df["trade_date"].iloc[0]
        return out
    except Exception:
        return pd.DataFrame()


def load_multisession_depth_from_mysql(
    symbol: str,
    mysql_config: dict,
    max_sessions: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str]]:
    """
    Loads multi-session price depth summary from MySQL for heatmap visualization.
    Returns (raw_multi_df, poc_by_date_df, error_or_None).
    """
    try:
        from sqlalchemy import text
        from database import get_engine

        engine = get_engine(mysql_config)
        sym = symbol.upper().strip()
        q = text(
            """
            SELECT trade_date, price, buy_volume, sell_volume, other_volume, total_volume, trade_count
            FROM price_depth_summary
            WHERE symbol = :symbol
            ORDER BY trade_date DESC, price ASC
            """
        )
        df = pd.read_sql(q, con=engine, params={"symbol": sym})
        if df is None or df.empty:
            return pd.DataFrame(), pd.DataFrame(), f"Chưa có dữ liệu lịch sử đa phiên cho {sym} trong MySQL."

        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
        df["price"] = _prices_to_k_vnd(df["price"]).round(2)
        recent_dates = sorted(df["trade_date"].unique())[-max_sessions:]
        df = df[df["trade_date"].isin(recent_dates)].copy()
        df["delta"] = df["buy_volume"] - df["sell_volume"]

        # POC migration per session
        poc_rows = []
        for d, grp in df.groupby("trade_date"):
            idx = grp["total_volume"].idxmax()
            r = grp.loc[idx]
            poc_rows.append(
                {
                    "trade_date": d,
                    "poc_price": float(r["price"]),
                    "poc_volume": float(r["total_volume"]),
                    "session_volume": float(grp["total_volume"].sum()),
                    "session_delta": float(grp["delta"].sum()),
                }
            )
        poc_df = pd.DataFrame(poc_rows).sort_values("trade_date").reset_index(drop=True)
        return df.reset_index(drop=True), poc_df, None
    except Exception as exc:
        return pd.DataFrame(), pd.DataFrame(), f"Không kết nối được MySQL: {exc}"


def list_saved_sessions_mysql(mysql_config: dict) -> pd.DataFrame:
    try:
        from database import get_saved_sessions_from_mysql
        return get_saved_sessions_from_mysql(mysql_config)
    except Exception:
        return pd.DataFrame()


def batch_sync_profiles_to_mysql(
    symbols: List[str],
    mysql_config: dict,
    page_size: int = 8000,
    max_workers: int = 4,
) -> Tuple[int, List[str]]:
    """Fetch intraday profiles for multiple symbols and persist to MySQL."""
    ok_count = 0
    errors: List[str] = []

    def _job(sym: str):
        raw_df, err = fetch_symbol_intraday_raw.__wrapped__(sym, page_size=page_size)
        if err or raw_df.empty:
            return sym, False, err or "Rỗng"
        profile_df, _, _, summary = compute_volume_profile_metrics(raw_df)
        if profile_df.empty or not summary.get("trade_date"):
            return sym, False, "Không tính được profile"
        ok, msg = save_profile_to_mysql(sym, summary["trade_date"], profile_df, raw_df, mysql_config)
        return sym, ok, msg

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_job, s): s for s in symbols}
        for f in as_completed(futs):
            sym, ok, msg = f.result()
            if ok:
                ok_count += 1
            else:
                errors.append(f"{sym}: {msg}")
    return ok_count, errors
