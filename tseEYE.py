import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.ticker import FuncFormatter, Locator, NullLocator
from matplotlib.gridspec import GridSpec

try:
    from scipy.signal import find_peaks
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False


# ============================================================
#  پارس مقاوم زمان (جلالی/میلادی/عدد ۸ رقمی/رشته)
# ============================================================
_PERSIAN_DIGITS_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def _normalize_digits(series):
    try:
        return series.astype(str).str.translate(_PERSIAN_DIGITS_TRANS).str.strip()
    except Exception:
        return series


def parse_time_column(series):
    # اگر ستون از قبل datetime باشد، مستقیماً مسیر datetime را طی می‌کند
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce"), "datetime"

    s_str = _normalize_digits(series)
    num = pd.to_numeric(s_str, errors="coerce")
    if num.notna().mean() >= 0.7:
        valid = num.dropna()
        med = float(np.median(np.abs(valid))) if len(valid) else 0
        if 10_000_000 <= med < 100_000_000:
            yrs = (valid // 10000).astype(int)
            if yrs.between(1200, 2200).mean() >= 0.7:
                return num, "yyyymmdd"
        if 100_000_000_000 <= med < 100_000_000_000_000:
            return num, "yyyymmddhhmmss"

    try:
        ext = s_str.str.extract(r"(?<!\d)(\d{4})\D{1,2}(\d{1,2})\D{1,2}(\d{1,2})(?!\d)")
        if ext.notna().all(axis=1).mean() >= 0.7:
            y = pd.to_numeric(ext[0], errors="coerce")
            if y.between(1200, 2200).mean() >= 0.7:
                return (y * 10000
                        + pd.to_numeric(ext[1], errors="coerce") * 100
                        + pd.to_numeric(ext[2], errors="coerce")), "yyyymmdd"
    except Exception:
        pass

    if s_str.str.contains(r"[-/:\sA-Za-z]", regex=True).mean() >= 0.5:
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y",
                    "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                parsed = pd.to_datetime(s_str, format=fmt, errors="coerce")
            except Exception:
                continue
            if parsed.notna().mean() >= 0.7:
                yrs = parsed.dt.year.dropna()
                if len(yrs) and 1900 <= float(yrs.median()) <= 2100:
                    return parsed, "datetime"

    if num.notna().mean() >= 0.7:
        return num, "sequence"
    return s_str.astype(str), "string"


def _format_yyyymmdd(vals):
    out = []
    for v in vals:
        try:
            iv = int(v)
            if iv >= 10_000_000:
                out.append(f"{iv // 10000:04d}-{(iv // 100) % 100:02d}-{iv % 100:02d}")
            else:
                out.append(str(iv))
        except Exception:
            out.append(str(v))
    return np.array(out)


def _datetime_to_int64_safe(parsed):
    try:
        arr = None
        if hasattr(parsed, "asi8"):
            arr = np.asarray(parsed.asi8, dtype=np.float64)
        elif hasattr(parsed, "view"):
            arr = pd.Series(parsed.view("int64").to_numpy(copy=True), dtype=np.float64)
        if arr is not None:
            arr = np.where(np.isfinite(arr), arr, 0).astype(np.int64)
            return arr
    except Exception:
        pass
    try:
        return parsed.map(lambda x: int(x.value) if pd.notna(x) else 0).to_numpy(dtype=np.int64)
    except Exception:
        return np.zeros(len(parsed), dtype=np.int64)


def sort_by_time_with_info(df, time_col):
    info = {"original_order": "unknown", "method": "none", "time_col_valid": False}
    if not time_col or time_col not in df.columns:
        return df.reset_index(drop=True), np.arange(len(df)).astype(str), info

    info["time_col_valid"] = True
    parsed, method = parse_time_column(df[time_col])
    info["method"] = method

    if method == "datetime":
        keys = _datetime_to_int64_safe(parsed)
    else:
        keys = pd.to_numeric(parsed, errors="coerce").fillna(0).to_numpy(dtype=np.int64)

    if len(keys) > 1:
        diffs = np.diff(keys)
        up, dn = int(np.sum(diffs > 0)), int(np.sum(diffs < 0))
        eq = int(np.sum(diffs == 0))
        info["original_order"] = ("ascending" if up > dn + eq
                                  else "descending" if dn > up + eq else "mixed")

    order = np.argsort(keys, kind="stable")
    df_sorted = df.iloc[order].reset_index(drop=True)

    if method == "datetime":
        t_labels = pd.to_datetime(df[time_col].iloc[order], errors="coerce").dt.strftime("%Y-%m-%d").fillna("?").to_numpy()
    elif method == "yyyymmdd":
        t_labels = _format_yyyymmdd(keys[order])
    elif method == "yyyymmddhhmmss":
        vals = keys[order].astype("int64")
        t_labels = np.array([
            f"{v // 10000000000:04d}-{(v // 100000000) % 100:02d}-{(v // 1000000) % 100:02d}"
            for v in vals
        ])
    elif method == "sequence":
        t_labels = np.array([f"#{int(v)}" for v in keys[order]])
    else:
        t_labels = df[time_col].iloc[order].astype(str).to_numpy()
    return df_sorted, t_labels, info


# ============================================================
#  محورها و فرمت‌کننده‌ها (بدون نماد علمی)
# ============================================================
class WaveDateLocator(Locator):
    def __init__(self, boundaries, max_ticks=8):
        super().__init__()
        self.boundaries = np.asarray(sorted(set(int(p) for p in boundaries)), dtype=int)
        self.max_ticks = max_ticks

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        if vmax <= vmin:
            return np.array([vmin, vmax])
        lo, hi = vmin - 0.5, vmax + 0.5
        if hi - lo <= 10:
            return np.linspace(vmin, vmax, min(5, max(2, int(hi - lo) + 1)))
        if len(self.boundaries) == 0:
            return np.linspace(vmin, vmax, 5)

        vis = self.boundaries[(self.boundaries >= lo) & (self.boundaries <= hi)]
        if len(vis) == 0:
            nearest = self.boundaries[np.argsort(np.abs(self.boundaries - 0.5 * (vmin + vmax)))[:2]]
            extra = np.linspace(vmin, vmax, 4)
            return np.sort(np.unique(np.round(np.concatenate([nearest, extra]))))
        if len(vis) > self.max_ticks:
            idx = np.linspace(0, len(vis) - 1, self.max_ticks).astype(int)
            vis = vis[idx]
        return np.sort(np.unique(vis.astype(float)))


def format_price_axis(v, pos=None):
    try:
        v = float(v)
    except Exception:
        return ""
    if not np.isfinite(v):
        return ""
    av = abs(v)
    if av >= 1000:
        return f"{v:,.0f}"
    if av >= 100:
        s = f"{v:,.1f}"
        return s.rstrip("0").rstrip(".")
    if av >= 1:
        s = f"{v:,.2f}"
        return s.rstrip("0").rstrip(".")
    return f"{v:.4f}".rstrip("0").rstrip(".")


def fmt_price(v):
    return format_price_axis(v)


class SmartPriceLocator(Locator):
    def __init__(self, is_log=False):
        super().__init__()
        self.is_log = is_log

    def _linear_ticks(self, vmin, vmax):
        span = vmax - vmin
        if span <= 0 or not np.isfinite(span):
            return np.array([vmin])
        raw_step = span / 6.0
        mag = 10.0 ** np.floor(np.log10(raw_step))
        norm = raw_step / mag
        step = 10 * mag
        for nice in (1.0, 2.0, 2.5, 5.0, 10.0):
            if norm <= nice:
                step = nice * mag
                break
        start = np.ceil(vmin / step) * step
        return np.arange(start, vmax + step * 0.001, step)

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            return np.array([])
        if self.is_log:
            vmin = max(vmin, 1e-9)
            vmax = max(vmax, vmin * 1.01)
            ratio = vmax / vmin
            if ratio <= 3.0:
                return self._linear_ticks(vmin, vmax)
            exps = np.arange(np.floor(np.log10(vmin)), np.ceil(np.log10(vmax)) + 1)
            ticks = []
            for e in exps:
                base = 10.0 ** e
                for m in (1.0, 2.0, 5.0):
                    v = m * base
                    if vmin * 0.999 <= v <= vmax * 1.001:
                        ticks.append(v)
            if len(ticks) > 8:
                ticks = [10.0 ** e for e in exps if vmin <= 10.0 ** e <= vmax]
            if len(ticks) < 2:
                return self._linear_ticks(vmin, vmax)
            return np.array(sorted(set(ticks)))
        return self._linear_ticks(vmin, vmax)


# ============================================================
#  هسته تحلیلی
# ============================================================
class VisualTrendAnalyzer:

    TYPE_META = {
        "up_strong":   {"label": "صعودی شدید",         "color": "#059669", "bg": "#d1fae5", "fg": "#065f46", "arrow": "▲▲"},
        "up_mild":     {"label": "صعودی ملایم",         "color": "#10b981", "bg": "#ecfdf5", "fg": "#047857", "arrow": "▲"},
        "sideways":    {"label": "خنثی",                "color": "#64748b", "bg": "#f1f5f9", "fg": "#334155", "arrow": "■"},
        "down_mild":   {"label": "نزولی ملایم",         "color": "#f87171", "bg": "#fff1f2", "fg": "#b91c1c", "arrow": "▼"},
        "down_strong": {"label": "نزولی سریع و شارپ",   "color": "#dc2626", "bg": "#fee2e2", "fg": "#991b1b", "arrow": "▼▼"},
    }

    @staticmethod
    def choose_scale(prices, mode="auto"):
        valid = prices[np.isfinite(prices) & (prices > 0)]
        if mode in ("log", "linear"):
            return mode
        if len(valid) < 2:
            return "linear"
        return "log" if np.max(valid) / max(np.min(valid), 1e-9) >= 1.55 else "linear"

    @staticmethod
    def compute_market_microstructure(close, open_p=None, high_p=None, low_p=None,
                                      volume=None, window=14):
        """
        خروجی:
          work_p, vol (ATR در فضای لگاریتمی با حذف قفل صف),
          locked_mask, unlock_mask, clv, body_pct, rvol, queue_score,
          rsi14, vol_sma9
        """
        n = len(close)
        log_c = np.log(np.maximum(close, 1e-9))
        prev = np.roll(log_c, 1); prev[0] = log_c[0]

        has_ohlc = (open_p is not None and high_p is not None and low_p is not None)
        if has_ohlc:
            valid_ohlc = (
                np.isfinite(open_p) & np.isfinite(high_p) & np.isfinite(low_p) &
                (open_p > 0) & (high_p > 0) & (low_p > 0) & (close > 0) &
                (high_p >= low_p)
            )
            lh = np.where(valid_ohlc, np.log(np.maximum(high_p, 1e-9)), log_c)
            ll = np.where(valid_ohlc, np.log(np.maximum(low_p, 1e-9)), log_c)
            rng = lh - ll
            locked = valid_ohlc & (
                (rng <= 0.0008) |
                (np.abs(high_p - low_p) <= 0.001 * close)
            )
        else:
            valid_ohlc = np.ones(n, dtype=bool)
            lh = ll = log_c
            rng = np.abs(np.diff(log_c, prepend=log_c[0]))
            locked = rng <= 0.0005

        # رویداد بازگشایی صف (اولین کندل غیرقفل بعد از حداقل یک کندل قفل)
        unlock = np.zeros(n, dtype=bool)
        for i in range(1, n):
            if locked[i - 1] and not locked[i]:
                unlock[i] = True

        # محاسبه TR بدون آلودگی کندل‌های قفل‌شده
        tr_raw = np.abs(log_c - prev)
        if has_ohlc:
            tr_ohlc = np.maximum.reduce([
                lh - ll,
                np.abs(lh - prev),
                np.abs(ll - prev),
            ])
            tr = np.where(valid_ohlc & (~locked), tr_ohlc, tr_raw)
        else:
            tr = np.where(~locked, tr_raw, np.nan)

        # جایگزینی مقادیر قفل/نان با میانه
        tr_pos = tr[np.isfinite(tr) & (tr > 0)]
        cap = float(np.percentile(tr_pos, 98)) if len(tr_pos) else 0.2
        cap = max(cap, 1e-4)
        fb = float(np.median(tr_pos)) if len(tr_pos) else 0.01
        fb = max(fb, 1e-4)
        tr_clean = np.where(np.isfinite(tr) & (tr > 0), np.minimum(tr, cap), fb)

        vol = pd.Series(tr_clean).rolling(window, min_periods=1).median().to_numpy()
        vol = np.where((~np.isfinite(vol)) | (vol <= 1e-8), fb, vol)

        # CLV و شکل کندل
        if has_ohlc:
            hl = np.maximum(high_p - low_p, 1e-9)
            clv = np.clip(((close - low_p) - (high_p - close)) / hl, -1.0, 1.0)
            body_pct = np.clip(np.abs(close - open_p) / hl, 0.0, 1.0)
        else:
            clv = np.where(close >= prev, 0.5, -0.5)
            body_pct = np.clip(np.abs(close - prev) / np.maximum(np.abs(close) + np.abs(prev), 1e-9), 0, 1)
        clv = np.where(locked, 0.0, clv)

        # حجم مؤثر و RVOL
        rvol = np.ones(n, dtype=float)
        vol_sma9 = None
        if volume is not None and len(volume) == n:
            v = np.maximum(volume.astype(float), 0.0)
            non_locked = (~locked) & (v > 0)
            base_med = float(np.nanmedian(v[non_locked])) if np.any(non_locked) else float(np.nanmedian(v)) if np.any(v > 0) else 1.0
            base_med = max(base_med, 1e-9)
            rvol = v / base_med
            vol_sma9 = pd.Series(v).rolling(9, min_periods=1).mean().to_numpy()

        # QueueScore: فشار نهفته صف (روزهای متوالی قفل × جهت)
        queue_score = np.zeros(n, dtype=float)
        run = 0
        side = 0
        for i in range(n):
            if locked[i]:
                # تشخیص سمت قفل از مقایسه با کندل قبلی
                if run == 0:
                    side = 1 if close[i] >= close[i - 1] else -1
                run += 1
                queue_score[i] = run * side
            else:
                if run > 0 and i > 0:
                    queue_score[i] = run * side  # اثر فشار نهفته روی کندل بازگشایی
                else:
                    queue_score[i] = 0.0
                run = 0
                side = 0

        # RSI(14)
        delta = np.diff(close, prepend=close[0])
        gain = pd.Series(np.where(delta > 0, delta, 0.0)).rolling(14, min_periods=1).mean().to_numpy()
        loss = pd.Series(np.where(delta < 0, -delta, 0.0)).rolling(14, min_periods=1).mean().to_numpy()
        rs = gain / np.maximum(loss, 1e-12)
        rsi14 = 100.0 - 100.0 / (1.0 + rs)
        rsi14 = np.where(loss <= 1e-12, 100.0, rsi14)

        return {
            "work_p": log_c,
            "vol": vol,
            "locked": locked,
            "unlock": unlock,
            "clv": clv,
            "body_pct": body_pct,
            "rvol": rvol,
            "queue_score": queue_score,
            "rsi14": rsi14,
            "vol_sma9": vol_sma9,
        }

    @staticmethod
    def find_salient_pivots(work_p, vol, min_bars, prom_mult=2.0):
        n = len(work_p)
        if n < 4:
            return [(0, "L"), (n - 1, "H")] if n > 1 else [(0, "L")]
        med_v = float(np.nanmedian(vol)) if len(vol) else 0.02
        prom = max(med_v * np.sqrt(max(min_bars, 2)) * prom_mult, 0.015)
        dist = max(2, min_bars // 2)

        if HAS_SCIPY:
            peaks, _ = find_peaks(work_p, prominence=prom, distance=dist)
            valleys, _ = find_peaks(-work_p, prominence=prom, distance=dist)
            pts = [(int(i), "H") for i in peaks] + [(int(i), "L") for i in valleys]
            pts.sort()
        else:
            pts = []
            direction = 0
            ext_i, ext_v = 0, work_p[0]
            for i in range(1, n):
                if direction == 0:
                    if work_p[i] - ext_v >= prom:
                        direction = 1; ext_i, ext_v = i, work_p[i]
                    elif ext_v - work_p[i] >= prom:
                        direction = -1; ext_i, ext_v = i, work_p[i]
                elif direction == 1:
                    if work_p[i] >= ext_v:
                        ext_i, ext_v = i, work_p[i]
                    elif ext_v - work_p[i] >= prom and (ext_i - (pts[-1][0] if pts else 0)) >= min_bars:
                        pts.append((ext_i, "H"))
                        direction = -1; ext_i, ext_v = i, work_p[i]
                else:
                    if work_p[i] <= ext_v:
                        ext_i, ext_v = i, work_p[i]
                    elif work_p[i] - ext_v >= prom and (ext_i - (pts[-1][0] if pts else 0)) >= min_bars:
                        pts.append((ext_i, "L"))
                        direction = 1; ext_i, ext_v = i, work_p[i]

        merged = []
        for idx, typ in pts:
            if merged and merged[-1][1] == typ:
                prev_idx = merged[-1][0]
                if typ == "H":
                    if work_p[idx] > work_p[prev_idx]:
                        merged[-1] = (idx, typ)
                else:
                    if work_p[idx] < work_p[prev_idx]:
                        merged[-1] = (idx, typ)
            else:
                merged.append((idx, typ))

        if not merged:
            if n > 1:
                return [(0, "L"), (n - 1, "H")] if work_p[-1] >= work_p[0] else [(0, "H"), (n - 1, "L")]
            return [(0, "L")]

        if merged[0][0] > 0:
            typ = "L" if merged[0][1] == "H" else "H"
            merged.insert(0, (0, typ))
        if merged[-1][0] < n - 1:
            typ = "H" if merged[-1][1] == "L" else "L"
            merged.append((n - 1, typ))

        out = []
        for idx, typ in merged:
            if out and out[-1][1] == typ:
                prev_idx = out[-1][0]
                if typ == "H":
                    if work_p[idx] > work_p[prev_idx]:
                        out[-1] = (idx, typ)
                else:
                    if work_p[idx] < work_p[prev_idx]:
                        out[-1] = (idx, typ)
            else:
                out.append((idx, typ))
        return [(int(a), b) for a, b in out]

    @classmethod
    def make_swings(cls, pivots, work_p, vol, close):
        raw = []
        for i in range(len(pivots) - 1):
            s, typ_s = pivots[i]
            e, typ_e = pivots[i + 1]
            if e <= s:
                continue
            raw.append(cls._build_raw_swing(s, e, typ_s, typ_e, work_p, vol, close))

        merged = []
        i = 0
        while i < len(raw):
            cur = raw[i].copy()
            if cur["is_neutral"]:
                j = i + 1
                while j < len(raw) and raw[j]["is_neutral"]:
                    nxt = raw[j]
                    new_hi = max(cur["hi_w"], nxt["hi_w"])
                    new_lo = min(cur["lo_w"], nxt["lo_w"])
                    w_cur = cur["hi_w"] - cur["lo_w"]
                    w_nxt = nxt["hi_w"] - nxt["lo_w"]
                    if (new_hi - new_lo) <= max(w_cur, w_nxt, 1e-6) * 2.1:
                        cur["e"] = nxt["e"]
                        cur["dur"] = max(cur["e"] - cur["s"], 1)
                        cur["net_log"] = float(work_p[cur["e"]] - work_p[cur["s"]])
                        cur["hi_w"] = new_hi
                        cur["lo_w"] = new_lo
                        cur["eff"] = abs(cur["net_log"]) / max(new_hi - new_lo, 1e-9)
                        cur["ret_pct"] = (close[cur["e"]] - close[cur["s"]]) / max(close[cur["s"]], 1e-9) * 100.0
                        cur["speed"] = abs(cur["ret_pct"]) / max(cur["dur"], 1)
                        j += 1
                    else:
                        break
                merged.append(cur)
                i = j
            else:
                merged.append(cur)
                i += 1

        split_result = []
        for sw in merged:
            split_result.extend(cls._split_embedded_range(sw, work_p, vol, close))

        for k, sw in enumerate(split_result):
            sw["id"] = k + 1
            sw["start_price"] = float(close[sw["s"]])
            sw["end_price"] = float(close[sw["e"]])
            sw["return_pct"] = (sw["end_price"] - sw["start_price"]) / max(sw["start_price"], 1e-9) * 100.0
            sw["dur"] = max(sw["e"] - sw["s"], 1)
            sw["speed_pct"] = abs(sw["return_pct"]) / sw["dur"]
            if sw.get("is_neutral"):
                sw["direction"] = "sideways"
            elif sw["return_pct"] >= 0 and sw["net_log"] >= 0:
                sw["direction"] = "up"
            elif sw["return_pct"] < 0 and sw["net_log"] < 0:
                sw["direction"] = "down"
            else:
                sw["direction"] = "up" if sw["net_log"] >= 0 else "down"
        return split_result

    @staticmethod
    def _build_raw_swing(s, e, typ_s, typ_e, work_p, vol, close):
        s = int(s); e = int(e)
        dur = max(e - s, 1)
        seg = work_p[s:e + 1]
        net = float(work_p[e] - work_p[s])
        hi_w, lo_w = float(np.max(seg)), float(np.min(seg))
        path = max(hi_w - lo_w, 1e-9)
        eff = abs(net) / path
        med_v = float(np.nanmedian(vol[s:e + 1])) if len(vol[s:e + 1]) else 0.02
        ret_pct = (close[e] - close[s]) / max(close[s], 1e-9) * 100.0
        speed = abs(ret_pct) / dur

        expected = med_v * np.sqrt(dur) * 1.1
        is_neutral = (
            (abs(net) < expected and abs(ret_pct) < 8.0)
            or (eff < 0.28 and abs(ret_pct) < 12.0)
            or (abs(ret_pct) < 3.0)
        )
        return {
            "s": s, "e": e, "dur": dur,
            "start_type": typ_s, "end_type": typ_e,
            "net_log": net,
            "hi_w": hi_w, "lo_w": lo_w,
            "eff": eff,
            "ret_pct": ret_pct,
            "speed": speed,
            "is_neutral": is_neutral,
            "box_flag": False,
        }

    @staticmethod
    def _split_embedded_range(sw, work_p, vol, close):
        s, e = int(sw["s"]), int(sw["e"])
        dur = e - s
        if dur < 30 or sw.get("box_flag"):
            return [sw]

        seg_log = work_p[s:e + 1]
        med_v = float(np.nanmedian(vol[s:e + 1])) if len(vol[s:e + 1]) else 0.02

        def make_box_and_break(box_s, box_e, brk_s, brk_e, box_hi, box_lo):
            box_sw = VisualTrendAnalyzer._build_raw_swing(
                box_s, box_e, "L", "H", work_p, vol, close)
            box_sw["is_neutral"] = True
            box_sw["box_flag"] = True
            box_sw["hi_w"] = box_hi
            box_sw["lo_w"] = box_lo
            box_sw["eff"] = abs(work_p[box_e] - work_p[box_s]) / max(box_hi - box_lo, 1e-9)
            brk_sw = VisualTrendAnalyzer._build_raw_swing(
                brk_s, brk_e, "H" if work_p[brk_e] < work_p[brk_s] else "L",
                "L" if work_p[brk_e] < work_p[brk_s] else "H",
                work_p, vol, close)
            brk_sw["is_neutral"] = False
            return [box_sw, brk_sw]

        k_min = max(14, int(dur * 0.22))
        k_max = dur - 8
        for k in range(k_min, k_max + 1, 2):
            pre = seg_log[:k]
            hi_w = float(np.percentile(pre, 92))
            lo_w = float(np.percentile(pre, 8))
            width = hi_w - lo_w
            if width < max(med_v * np.sqrt(k) * 0.9, 0.045):
                continue
            if abs(pre[-1] - pre[0]) > 0.40 * width:
                continue
            box_path = max(float(np.max(pre) - np.min(pre)), 1e-9)
            if abs(pre[-1] - pre[0]) / box_path > 0.42:
                continue
            tol = 0.22 * width
            touch_hi = int(np.sum(pre >= hi_w - tol))
            touch_lo = int(np.sum(pre <= lo_w + tol))
            if touch_hi < 2 or touch_lo < 2:
                continue
            rest = seg_log[k:]
            if len(rest) < 5:
                continue
            rest_move = abs(rest[-1] - rest[0])
            rest_range = max(float(np.max(rest) - np.min(rest)), 1e-9)
            rest_eff = rest_move / rest_range
            if rest_move >= max(0.85 * width, 1.4 * med_v * np.sqrt(len(rest))) and rest_eff >= 0.40:
                return make_box_and_break(s, s + k, s + k, e, hi_w, lo_w)

        for k in range(max(14, int(dur * 0.22)), dur - 8 + 1, 2):
            suf = seg_log[-k:]
            hi_w = float(np.percentile(suf, 92))
            lo_w = float(np.percentile(suf, 8))
            width = hi_w - lo_w
            if width < max(med_v * np.sqrt(k) * 0.9, 0.045):
                continue
            if abs(suf[-1] - suf[0]) > 0.40 * width:
                continue
            tol = 0.22 * width
            touch_hi = int(np.sum(suf >= hi_w - tol))
            touch_lo = int(np.sum(suf <= lo_w + tol))
            if touch_hi < 2 or touch_lo < 2:
                continue
            pre = seg_log[:dur - k + 1]
            if len(pre) < 5:
                continue
            pre_move = abs(pre[-1] - pre[0])
            pre_range = max(float(np.max(pre) - np.min(pre)), 1e-9)
            pre_eff = pre_move / pre_range
            if pre_move >= max(0.85 * width, 1.4 * med_v * np.sqrt(len(pre))) and pre_eff >= 0.40:
                brk_sw = VisualTrendAnalyzer._build_raw_swing(
                    s, e - k, "L" if work_p[s] < work_p[e - k] else "H",
                    "H" if work_p[s] < work_p[e - k] else "L",
                    work_p, vol, close)
                brk_sw["is_neutral"] = False
                box_sw = VisualTrendAnalyzer._build_raw_swing(
                    e - k, e, "H", "L", work_p, vol, close)
                box_sw["is_neutral"] = True
                box_sw["box_flag"] = True
                box_sw["hi_w"] = hi_w
                box_sw["lo_w"] = lo_w
                return [brk_sw, box_sw]

        return [sw]

    @staticmethod
    def classify_swings(swings, vol, med_vol_pct):
        sharp_speed = float(np.clip(med_vol_pct * 0.55, 0.85, 2.4))
        speeds = [sw["speed_pct"] for sw in swings if not sw["is_neutral"]]
        if len(speeds) >= 6:
            p65 = float(np.percentile(speeds, 65))
            sharp_speed = float(np.clip(0.5 * (sharp_speed + p65), 0.8, 2.8))

        for sw in swings:
            ret = sw["return_pct"]
            dur = sw["dur"]
            spd = sw["speed_pct"]
            eff = sw["eff"]

            if sw.get("is_neutral"):
                code = "sideways"
            else:
                is_sharp = (
                    (spd >= sharp_speed)
                    or (abs(ret) >= 18.0 and dur <= 25 and eff >= 0.35)
                    or (abs(ret) >= 12.0 and dur <= 8)
                    or (abs(ret) >= 25.0 and eff >= 0.45)
                )
                if ret > 0:
                    code = "up_strong" if is_sharp else "up_mild"
                else:
                    code = "down_strong" if is_sharp else "down_mild"

            sw["code"] = code
            sw["label"] = VisualTrendAnalyzer.TYPE_META[code]["label"]
            sw["color"] = VisualTrendAnalyzer.TYPE_META[code]["color"]
            sw["bg"] = VisualTrendAnalyzer.TYPE_META[code]["bg"]
            sw["fg"] = VisualTrendAnalyzer.TYPE_META[code]["fg"]
        return swings, sharp_speed

    # --------------------------------------------------------
    #  خط مرزی و کانال لنگر-محور
    # --------------------------------------------------------
    @staticmethod
    def _fit_boundary_line(seg, x_abs, anchors, is_upper, tol, overshoot_tol):
        best = None
        s0 = int(round(float(x_abs[0])))
        if len(anchors) < 2:
            m = (seg[-1] - seg[0]) / max(len(seg) - 1, 1)
            if is_upper:
                b = float(np.max(seg - m * x_abs))
            else:
                b = float(np.min(seg - m * x_abs))
            line = m * x_abs + b
            touches = int(np.sum(np.abs(seg - line) <= tol))
            return m, b, touches, 0.0

        for i in range(len(anchors)):
            for j in range(i + 1, len(anchors)):
                x1, x2 = int(anchors[i]), int(anchors[j])
                if x2 <= x1:
                    continue
                idx1 = x1 - s0
                idx2 = x2 - s0
                if idx1 < 0 or idx1 >= len(seg) or idx2 < 0 or idx2 >= len(seg):
                    continue
                y1, y2 = seg[idx1], seg[idx2]
                m = (y2 - y1) / float(x2 - x1)
                for k in range(len(anchors)):
                    xk = int(anchors[k])
                    idxk = xk - s0
                    if idxk < 0 or idxk >= len(seg):
                        continue
                    yk = seg[idxk]
                    b = yk - m * xk
                    line = m * x_abs + b
                    if is_upper:
                        overshoot = float(np.max(seg - line))
                        if overshoot > overshoot_tol:
                            continue
                    else:
                        overshoot = float(np.max(line - seg))
                        if overshoot > overshoot_tol:
                            continue
                    touches = int(np.sum(np.abs(seg - line) <= tol))
                    if touches < 1:
                        continue
                    score = touches - overshoot * 10
                    if best is None or score > best[0]:
                        best = (score, m, b, touches, overshoot)

        if best is None:
            m = (seg[-1] - seg[0]) / max(len(seg) - 1, 1)
            if is_upper:
                b = float(np.max(seg - m * x_abs))
            else:
                b = float(np.min(seg - m * x_abs))
            line = m * x_abs + b
            touches = int(np.sum(np.abs(seg - line) <= tol))
            return m, b, touches, 0.0
        return best[1], best[2], best[3], best[4]

    @classmethod
    def build_channel(cls, sw, work_p, vol):
        s, e = int(sw["s"]), int(sw["e"])
        dur = e - s
        if dur < 4:
            return None

        seg = work_p[s:e + 1]
        x_abs = np.arange(s, e + 1, dtype=float)
        med_v = float(np.nanmedian(vol[s:e + 1])) if len(vol[s:e + 1]) else 0.02
        touch_tol = max(med_v * 0.6, 0.008)
        overshoot_tol = max(med_v * 0.3, 0.004)

        if sw["code"] == "sideways" or sw.get("box_flag"):
            hi_w = sw.get("hi_w")
            lo_w = sw.get("lo_w")
            if hi_w is None or lo_w is None or hi_w <= lo_w:
                hi_w = float(np.percentile(seg, 92))
                lo_w = float(np.percentile(seg, 8))
            width = hi_w - lo_w
            if width < max(med_v * 1.2, 0.012):
                return None
            touch_hi = int(np.sum(np.abs(seg - hi_w) <= touch_tol * 1.5))
            touch_lo = int(np.sum(np.abs(seg - lo_w) <= touch_tol * 1.5))
            if not sw.get("box_flag") and (touch_hi < 2 or touch_lo < 2):
                return None
            return {
                "kind": "box",
                "kind_label": "جعبه رنج خنثی",
                "s": s, "e": e,
                "m": 0.0, "b_lo": float(lo_w), "b_hi": float(hi_w),
                "m_upper": 0.0, "b_upper": float(hi_w),
                "m_lower": 0.0, "b_lower": float(lo_w),
                "width": float(width),
                "touch_lo": touch_lo, "touch_hi": touch_hi,
                "containment": 1.0,
                "is_box": True,
                "anchor_lo": (s, float(np.exp(lo_w))),
                "anchor_hi": (e, float(np.exp(hi_w))),
                "env": None,
            }

        local_min_bars = max(2, min(8, dur // 8))
        local_pivs = cls.find_salient_pivots(seg, vol[s:e + 1], local_min_bars, prom_mult=1.1)
        high_idx = [s + int(p) for p, typ in local_pivs if typ == "H" and 0 <= p <= dur]
        low_idx = [s + int(p) for p, typ in local_pivs if typ == "L" and 0 <= p <= dur]
        if s not in low_idx and seg[0] <= seg[min(dur, 5)]:
            low_idx.insert(0, s)
        if s not in high_idx and seg[0] >= seg[min(dur, 5)]:
            high_idx.insert(0, s)
        if e not in low_idx and seg[-1] <= seg[max(0, dur - 5)]:
            low_idx.append(e)
        if e not in high_idx and seg[-1] >= seg[max(0, dur - 5)]:
            high_idx.append(e)
        high_idx = sorted(set(int(x) for x in high_idx))
        low_idx = sorted(set(int(x) for x in low_idx))

        is_up = (sw["direction"] == "up")
        base_candidates = low_idx if is_up else high_idx
        opp_candidates = high_idx if is_up else low_idx

        best_parallel = None
        if len(base_candidates) >= 2:
            for i in range(len(base_candidates)):
                for j in range(i + 1, len(base_candidates)):
                    x1, x2 = int(base_candidates[i]), int(base_candidates[j])
                    if x2 <= x1:
                        continue
                    y1, y2 = work_p[x1], work_p[x2]
                    m = (y2 - y1) / float(x2 - x1)
                    if is_up:
                        if m < -0.001 or m > 0.05:
                            continue
                    else:
                        if m > 0.001 or m < -0.05:
                            continue
                    b_base = y1 - m * x1
                    line_base = m * x_abs + b_base
                    if is_up:
                        if np.any(seg < line_base - overshoot_tol):
                            continue
                    else:
                        if np.any(seg > line_base + overshoot_tol):
                            continue
                    for opp in opp_candidates:
                        if not (x1 <= opp <= e):
                            continue
                        b_opp = work_p[opp] - m * opp
                        if is_up:
                            if b_opp < b_base - 1e-9:
                                continue
                            line_opp = m * x_abs + b_opp
                            if np.any(seg > line_opp + overshoot_tol):
                                continue
                            tb = int(np.sum(np.abs(seg - line_base) <= touch_tol))
                            to = int(np.sum(np.abs(seg - line_opp) <= touch_tol))
                            if tb < 1 or to < 1:
                                continue
                            width = b_opp - b_base
                            if width < max(med_v * 1.2, 0.012):
                                continue
                            inside = (seg >= line_base - overshoot_tol) & (seg <= line_opp + overshoot_tol)
                            containment = float(np.mean(inside))
                            if containment < 0.50:
                                continue
                            score = tb + to + containment * 2 - width * 0.1
                            if best_parallel is None or score > best_parallel[0]:
                                best_parallel = (score, m, b_base, b_opp, tb, to, width, containment)
                        else:
                            if b_opp > b_base + 1e-9:
                                continue
                            line_opp = m * x_abs + b_opp
                            if np.any(seg < line_opp - overshoot_tol):
                                continue
                            tb = int(np.sum(np.abs(seg - line_base) <= touch_tol))
                            to = int(np.sum(np.abs(seg - line_opp) <= touch_tol))
                            if tb < 1 or to < 1:
                                continue
                            width = b_base - b_opp
                            if width < max(med_v * 1.2, 0.012):
                                continue
                            inside = (seg <= line_base + overshoot_tol) & (seg >= line_opp - overshoot_tol)
                            containment = float(np.mean(inside))
                            if containment < 0.50:
                                continue
                            score = tb + to + containment * 2 - width * 0.1
                            if best_parallel is None or score > best_parallel[0]:
                                best_parallel = (score, m, b_opp, b_base, to, tb, width, containment)

        if best_parallel is not None:
            score, m, b_lo, b_hi, touch_lo, touch_hi, width, containment = best_parallel
            if b_hi < b_lo:
                b_hi, b_lo = b_lo, b_hi
                touch_hi, touch_lo = touch_lo, touch_hi
            idx_lo = int(np.argmin(np.abs(seg - (m * x_abs + b_lo))))
            idx_hi = int(np.argmin(np.abs(seg - (m * x_abs + b_hi))))
            return {
                "kind": "true_channel",
                "kind_label": "کانال موازی معتبر (تماس دوطرفه)",
                "s": s, "e": e,
                "m": float(m), "b_lo": float(b_lo), "b_hi": float(b_hi),
                "m_upper": float(m), "b_upper": float(b_hi),
                "m_lower": float(m), "b_lower": float(b_lo),
                "width": float(width),
                "touch_lo": int(touch_lo), "touch_hi": int(touch_hi),
                "containment": float(containment),
                "is_box": False,
                "anchor_lo": (s + idx_lo, float(np.exp(m * (s + idx_lo) + b_lo))),
                "anchor_hi": (s + idx_hi, float(np.exp(m * (s + idx_hi) + b_hi))),
                "env": None,
            }

        m_u, b_u, touch_u, _ = cls._fit_boundary_line(seg, x_abs, high_idx, True, touch_tol, overshoot_tol)
        m_l, b_l, touch_l, _ = cls._fit_boundary_line(seg, x_abs, low_idx, False, touch_tol, overshoot_tol)

        width_start = (m_u * s + b_u) - (m_l * s + b_l) if m_u is not None and m_l is not None else 0
        width_end = (m_u * e + b_u) - (m_l * e + b_l) if m_u is not None and m_l is not None else 0

        kind = "trendline_env"
        kind_label = "خط روند غالب + پوش ATR"
        if m_u is not None and m_l is not None and touch_u >= 1 and touch_l >= 1 and width_start > 0 and width_end > 0:
            if width_end < width_start * 0.82:
                kind = "wedge"
                kind_label = "گوه همگرا (Wedge)"
            elif width_end > width_start * 1.25:
                kind = "broadening"
                kind_label = "الگوی واگرا (Broadening)"

        if kind in ("wedge", "broadening"):
            idx_lo = int(np.argmin(np.abs(seg - (m_l * x_abs + b_l))))
            idx_hi = int(np.argmin(np.abs(seg - (m_u * x_abs + b_u))))
            return {
                "kind": kind,
                "kind_label": kind_label,
                "s": s, "e": e,
                "m": float(0.5 * (m_u + m_l)),
                "b_lo": float(b_l), "b_hi": float(b_u),
                "m_upper": float(m_u), "b_upper": float(b_u),
                "m_lower": float(m_l), "b_lower": float(b_l),
                "width": float(max(0.5 * (width_start + width_end), 1e-6)),
                "touch_lo": int(touch_l), "touch_hi": int(touch_u),
                "containment": 0.0,
                "is_box": False,
                "anchor_lo": (s + idx_lo, float(np.exp(m_l * (s + idx_lo) + b_l))),
                "anchor_hi": (s + idx_hi, float(np.exp(m_u * (s + idx_hi) + b_u))),
                "env": None,
            }

        if sw["direction"] == "down":
            m_dom, b_dom = m_u, b_u
        else:
            m_dom, b_dom = m_l, b_l
        if m_dom is None:
            return None
        env_w = max(med_v * 1.8, 0.015)
        b_lo = b_dom - env_w
        b_hi = b_dom + env_w
        idx_lo = int(np.argmin(np.abs(seg - (m_dom * x_abs + b_lo))))
        idx_hi = int(np.argmin(np.abs(seg - (m_dom * x_abs + b_hi))))
        return {
            "kind": "trendline_env",
            "kind_label": kind_label,
            "s": s, "e": e,
            "m": float(m_dom), "b_lo": float(b_lo), "b_hi": float(b_hi),
            "m_upper": float(m_dom), "b_upper": float(b_hi),
            "m_lower": float(m_dom), "b_lower": float(b_lo),
            "width": float(2 * env_w),
            "touch_lo": 0, "touch_hi": 0,
            "containment": 0.0,
            "is_box": False,
            "anchor_lo": (s + idx_lo, float(np.exp(m_dom * (s + idx_lo) + b_lo))),
            "anchor_hi": (s + idx_hi, float(np.exp(m_dom * (s + idx_hi) + b_hi))),
            "env": {"m": float(m_dom), "b_dom": float(b_dom), "half_width": float(env_w)},
        }

    # --------------------------------------------------------
    #  چرخه عمر کانال + کپی/پیست موازی (قانون دستی کاربر)
    # --------------------------------------------------------
    @classmethod
    def propagate_channel_and_shifts(cls, ch, sw, work_p, vol,
                                     volume=None, locked=None, unlock=None,
                                     rvol=None, clv=None, queue_score=None,
                                     n=None, proj_bars=28):
        """
        پس از ساخت کانال اصلی:
        1) تا اولین شکست معتبر امتداد می‌دهد.
        2) اگر به بالا شکست -> کانال کپی و به‌اندازه یک عرض کامل به بالا پیست می‌شود
           (b_lo_new = b_hi_old, b_hi_new = b_hi_old + W) با همان شیب.
        3) اگر به پایین شکست -> چون کانال نزولی جدید لنگردار هنوز نداریم، همان کانال
           کپی و یک عرض کامل به پایین پیست می‌شود (b_hi_new = b_lo_old, b_lo_new = b_lo_old - W).
        4) زنجیره شکست‌ها/کپی‌ها ادامه می‌یابد تا انتهای داده و یک امتداد آینده‌نگر محدود.
        """
        if ch is None:
            return {
                "state": "none", "label": "بدون کانال", "original_end": sw["e"],
                "break_idx": None, "target": None, "shifted_channels": [],
                "copied_rule_text": "",
            }

        s0, e0 = int(ch["s"]), int(ch["e"])
        if n is None:
            n = len(work_p)

        med_v = float(np.nanmedian(vol[s0:e0 + 1])) if e0 > s0 else 0.02
        break_tol = max(med_v * 0.6, 0.008)
        dur = max(e0 - s0, 1)
        look_end = min(n - 1, e0 + max(12, min(60, int(dur * 1.4))))

        # اگر box است، شکست واقعی فقط وقتی معنا دارد که از کف/سقف جعبه خارج شود
        m_u = float(ch["m_upper"]); b_u = float(ch["b_upper"])
        m_l = float(ch["m_lower"]); b_l = float(ch["b_lower"])
        W = max(float(ch["b_hi"]) - float(ch["b_lo"]), 0.01)

        # تابع بررسی تأیید شکست در جهت direction ('up' or 'down')
        def check_confirm(i, direction, m_u_i, b_u_i, m_l_i, b_l_i):
            # تأیید ۲ کلوز یا ۱ کلوز + (بازگشایی صف/حجم بالا/CLV قوی)
            def outside(j):
                if j >= n:
                    return False
                p = work_p[j]
                if direction == "up":
                    return p > (m_u_i * j + b_u_i) + break_tol
                else:
                    return p < (m_l_i * j + b_l_i) - break_tol

            if not outside(i):
                return False, False
            if outside(i + 1):
                return True, True
            vol_ok = False
            if rvol is not None and i < len(rvol) and rvol[i] >= 1.35 and not (locked is not None and locked[i]):
                vol_ok = True
            if clv is not None and i < len(clv):
                if direction == "up" and clv[i] >= 0.40:
                    vol_ok = True
                if direction == "down" and clv[i] <= -0.40:
                    vol_ok = True
            if queue_score is not None and i < len(queue_score):
                if direction == "up" and queue_score[i] > 1.5:
                    vol_ok = True
                if direction == "down" and queue_score[i] < -1.5:
                    vol_ok = True
            return (vol_ok, False)

        break_dir = None
        break_idx = None
        fakeout = False
        pending_queue = False

        for i in range(e0 + 1, look_end + 1):
            is_locked = bool(locked[i]) if (locked is not None and i < len(locked)) else False
            up_th = m_u * i + b_u
            lo_th = m_l * i + b_l
            p = work_p[i]
            if is_locked:
                if p > up_th + break_tol or p < lo_th - break_tol:
                    pending_queue = True
                continue

            if p > up_th + break_tol:
                ok, need_next = check_confirm(i, "up", m_u, b_u, m_l, b_l)
                if ok:
                    break_dir, break_idx = "up", i
                    break
                elif need_next:
                    break_dir, break_idx = "up", i
                    break
                else:
                    pending_queue = True
            elif p < lo_th - break_tol:
                ok, need_next = check_confirm(i, "down", m_u, b_u, m_l, b_l)
                if ok:
                    break_dir, break_idx = "down", i
                    break
                elif need_next:
                    break_dir, break_idx = "down", i
                    break
                else:
                    pending_queue = True
            else:
                if pending_queue and up_th - break_tol <= p <= up_th + break_tol:
                    fakeout = True
                if pending_queue and lo_th - break_tol <= p <= lo_th + break_tol:
                    fakeout = True
                pending_queue = False

        # نرخ رشد داخل کانال برای رفتار پس از الگو
        inside_moves = np.abs(np.diff(work_p[s0:e0 + 1])) if e0 > s0 else np.array([med_v])
        avg_inside = float(np.nanmean(inside_moves)) if len(inside_moves) else med_v

        shifted_channels = []
        state = "intact"
        label = "کانال سالم/فعال (بدون شکست تأییدشده)"
        target = None

        if break_dir is None:
            if fakeout:
                state = "fakeout"
                label = "نفوذ کاذب (کلوز برگشت داخل) — کانال سالم"
            return {
                "state": state, "label": label, "original_end": n - 1,
                "break_idx": None, "target": None,
                "shifted_channels": shifted_channels,
                "copied_rule_text": "",
            }

        # بررسی رفتار پس از الگو (NeoWave)
        post_ok = True
        if break_idx + 3 < n:
            after_move = abs(work_p[min(break_idx + 3, n - 1)] - work_p[break_idx])
            if avg_inside > 0 and (after_move / 3.0) < 0.9 * avg_inside:
                post_ok = False

        if not post_ok:
            state = "weak"
            label = ("شکست مشکوک به بالا (رفتار پس از الگو ضعیف)"
                     if break_dir == "up" else "شکست مشکوک به پایین (رفتار پس از الگو ضعیف)")

        # هدف Measured Move
        target = float(np.exp(work_p[break_idx] + (W if break_dir == "up" else -W)))

        # ساخت اولین کانال کپی‌شده موازی
        orig_m = float(ch["m"])
        orig_b_lo = float(ch["b_lo"])
        orig_b_hi = float(ch["b_hi"])
        orig_W = max(orig_b_hi - orig_b_lo, 0.01)

        if break_dir == "up":
            # پیست بالای کانال: لبه بالایی قدیم = لبه پایینی جدید
            s_new = int(break_idx)
            b_lo_new = orig_b_hi
            b_hi_new = orig_b_hi + orig_W
            copy_desc = "کانال کپی‌شده موازی در بالا (لبه بالایی قبلی = کف کانال جدید)"
        else:
            # پیست پایین کانال (چون کانال نزولی جدید هنوز داده/لنگر ندارد):
            # لبه پایینی قدیم = سقف کانال جدید
            s_new = int(break_idx)
            b_hi_new = orig_b_lo
            b_lo_new = orig_b_lo - orig_W
            copy_desc = "کانال کپی‌شده موازی در پایین (لبه پایینی قبلی = سقف کانال جدید — نبود لنگر کانال نزولی جدید)"

        # اسکن کانال‌های کپی‌شده (زنجیره)
        cur_s = s_new
        cur_m = orig_m
        cur_b_lo = b_lo_new
        cur_b_hi = b_hi_new
        cur_W = orig_W
        cur_dir_break = break_dir
        chain_idx = 0

        while cur_s < n - 1 and chain_idx < 4:
            chain_idx += 1
            cur_e_scan = n - 1
            next_break = None

            for j in range(cur_s + 1, n):
                is_locked = bool(locked[j]) if (locked is not None and j < len(locked)) else False
                if is_locked:
                    continue
                lo_j = cur_m * j + cur_b_lo
                hi_j = cur_m * j + cur_b_hi
                p = work_p[j]

                # شکست به بالا از کانال کپی‌شده؟
                if p > hi_j + break_tol:
                    nxt_ok = (j + 1 < n and work_p[j + 1] > cur_m * (j + 1) + cur_b_hi + break_tol)
                    if nxt_ok or (rvol is not None and j < len(rvol) and rvol[j] >= 1.3):
                        next_break = ("up", j)
                        break
                # شکست به پایین از کانال کپی‌شده؟
                elif p < lo_j - break_tol:
                    nxt_ok = (j + 1 < n and work_p[j + 1] < cur_m * (j + 1) + cur_b_lo - break_tol)
                    if nxt_ok or (rvol is not None and j < len(rvol) and rvol[j] >= 1.3):
                        next_break = ("down", j)
                        break

            end_this = next_break[1] if next_break else cur_e_scan
            shifted_channels.append({
                "s": cur_s,
                "e": end_this,
                "m": cur_m,
                "b_lo": cur_b_lo,
                "b_hi": cur_b_hi,
                "width": cur_W,
                "active": (next_break is None),
                "break_info": next_break,
                "label": copy_desc if chain_idx == 1 else f"کانال کپی‌شده موازی (پله {chain_idx})",
                "proj_bars": proj_bars if next_break is None else 0,
            })

            if next_break is None:
                break

            bdir, bj = next_break
            if bdir == "up":
                cur_s = bj
                cur_b_lo = cur_b_hi
                cur_b_hi = cur_b_hi + cur_W
            else:
                cur_s = bj
                cur_b_hi = cur_b_lo
                cur_b_lo = cur_b_lo - cur_W
            cur_dir_break = bdir

        if break_dir == "up":
            state = "confirmed_break_up"
            label = "شکست تأییدشده به بالا ↑ | کانال موازی کپی‌شده در بالا فعال است"
        else:
            state = "confirmed_break_down"
            label = "شکست تأییدشده به پایین ↓ | کانال موازی کپی‌شده در پایین (جایگزین موقت کانال نزولی جدید)"

        return {
            "state": state,
            "label": label,
            "original_end": int(break_idx),
            "break_idx": int(break_idx),
            "break_dir": break_dir,
            "target": target,
            "shifted_channels": shifted_channels,
            "copied_rule_text": copy_desc,
            "post_pattern_ok": post_ok,
        }

    # --------------------------------------------------------
    #  فیب محلی ۳ سطحی + فیب گسترش ناحیه‌ای کلان
    # --------------------------------------------------------
    @classmethod
    def build_local_fib(cls, sw, work_p, swings, n):
        if sw["code"] == "sideways" or sw.get("box_flag"):
            return None
        s, e = int(sw["s"]), int(sw["e"])
        if e - s < 2:
            return None
        ws, we = float(work_p[s]), float(work_p[e])
        if abs(we - ws) < 0.04:
            return None

        ret_end = min(n - 1, e + max(12, int((e - s) * 1.6)))
        for nxt in swings:
            if nxt["s"] >= e:
                if nxt["code"] == "sideways" or (nxt["return_pct"] > 0) != (sw["return_pct"] > 0):
                    ret_end = min(n - 1, max(e + 1, nxt["e"]))
                break
        if e >= n - 15:
            ret_end = n - 1

        levels = []
        for r in (0.382, 0.5, 0.618):
            lw = we - (we - ws) * r
            levels.append({"ratio": r, "price": float(np.exp(lw))})
        return {
            "s": s, "e": e, "ret_end": int(ret_end),
            "start_price": float(np.exp(ws)),
            "end_price": float(np.exp(we)),
            "levels": levels,
            "direction": "up" if we > ws else "down",
            "amp_log": float(abs(we - ws)),
        }

    @staticmethod
    def build_macro_fib_zones(close, work_p, n):
        """
        فیب ناحیه‌ای گسترش‌یافته (مثل تنظیم دستی کاربر روی اهرم):
        لنگر 0 = کمترین کف تاریخی؛ لنگر 1 = اولین/بزرگ‌ترین سقف ساختاری پس از آن (موج 1/شکست رنج).
        نسبت‌ها تا 6.854 با باندهای رنگی.
        از درون‌یابی خطی قیمت استفاده می‌شود (مطابق تنظیم دستی کاربر روی نمودار لگاریتمی).
        """
        if n < 40:
            return None
        idx_min = int(np.argmin(close))
        if idx_min >= n - 15:
            # اگر کف در انتهاست، کف قبلی بزرگ را بگیر
            idx_min = int(np.argmin(close[:max(10, n - 15)]))
        p0 = float(close[idx_min])
        if p0 <= 0:
            return None

        # پیدا کردن سقف ساختاری بعد از کف که بزرگ‌ترین رنج اولیه/شکست را بدهد
        post = close[idx_min:]
        idx_max_rel = int(np.argmax(post))
        idx_max = idx_min + idx_max_rel
        if idx_max <= idx_min + 5:
            # اگر بلافاصله در کف هستیم، بزرگ‌ترین سقف کل سری
            idx_max = int(np.argmax(close))
            if idx_max <= idx_min:
                idx_min = int(np.argmin(close[:idx_max])) if idx_max > 5 else 0
                p0 = float(close[idx_min])
        p1 = float(close[idx_max])
        if p1 <= p0 * 1.15:
            # سقف بزرگ‌تری در کل سری هست
            idx_max = int(np.argmax(close))
            p1 = float(close[idx_max])
            if p1 <= p0 * 1.15:
                return None

        ratios = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0,
                  1.272, 1.618, 2.272, 2.618, 3.272, 4.236, 6.854]
        bands = []
        colors = ["#fee2e2", "#fecaca", "#fed7aa", "#fef08a", "#bbf7d0",
                  "#a5f3fc", "#bae6fd", "#c7d2fe", "#ddd6fe", "#fbcfe8",
                  "#fecdd3", "#e2e8f0", "#cbd5e1"]
        for i, r in enumerate(ratios):
            price = p0 + r * (p1 - p0)
            bands.append({"ratio": r, "price": float(price)})
        return {
            "idx0": idx_min, "idx1": idx_max,
            "p0": p0, "p1": p1,
            "ratios": ratios, "bands": bands,
            "colors": colors,
        }

    @classmethod
    def select_global_fib(cls, swings, work_p, vol, n):
        if not swings:
            return None
        cur = work_p[-1]
        for sw in reversed(swings):
            if sw["code"] == "sideways" or sw.get("box_flag") or sw["e"] >= n - 3:
                continue
            amp = abs(work_p[sw["e"]] - work_p[sw["s"]])
            dur = max(sw["e"] - sw["s"], 1)
            med_v = float(np.nanmedian(vol[sw["s"]:sw["e"] + 1]))
            if amp < max(med_v * np.sqrt(dur) * 2.2, np.log(1.08)):
                continue
            if sw["direction"] == "up":
                if cur < work_p[sw["e"]] - 0.10 * amp and cur > work_p[sw["s"]] + 0.03 * amp:
                    fib = cls.build_local_fib(sw, work_p, swings, n)
                    if fib:
                        fib["ret_end"] = n - 1
                        fib["retrace_ratio"] = (work_p[sw["e"]] - cur) / max(amp, 1e-9)
                        return fib
            else:
                if cur > work_p[sw["e"]] + 0.10 * amp and cur < work_p[sw["s"]] - 0.03 * amp:
                    fib = cls.build_local_fib(sw, work_p, swings, n)
                    if fib:
                        fib["ret_end"] = n - 1
                        fib["retrace_ratio"] = (cur - work_p[sw["e"]]) / max(amp, 1e-9)
                        return fib
        return None

    # --------------------------------------------------------
    #  ساختار داخلی (الیوت/NeoWave) و ساختار بازار BOS/CHoCH
    # --------------------------------------------------------
    @classmethod
    def analyze_nested_structure(cls, sw, work_p, vol, close):
        s, e = int(sw["s"]), int(sw["e"])
        dur = e - s
        if dur < 10:
            return None
        seg_log = work_p[s:e + 1]
        seg_vol = vol[s:e + 1]
        child_min_bars = int(np.clip(round(np.sqrt(dur) / 2.2), 2, 10))
        piv_local = cls.find_salient_pivots(seg_log, seg_vol, child_min_bars, prom_mult=1.25)
        if len(piv_local) < 3:
            return {"pattern": "ساختار ساده", "sub_count": 0, "sub_waves": [], "summary": "امواج داخلی برجسته‌ای یافت نشد."}

        sub = []
        for i in range(len(piv_local) - 1):
            a, b = int(piv_local[i][0]), int(piv_local[i + 1][0])
            if b <= a:
                continue
            a_abs, b_abs = s + a, s + b
            net = float(work_p[b_abs] - work_p[a_abs])
            ret = (close[b_abs] - close[a_abs]) / max(close[a_abs], 1e-9) * 100.0
            sub.append({
                "s": a_abs, "e": b_abs, "dur": max(b_abs - a_abs, 1),
                "net": net, "ret": ret,
                "dir": "up" if net >= 0 else "down",
                "amp": abs(net),
            })

        pattern = "ساختار ترکیبی"
        summary = ""
        three_of_three = False

        if len(sub) >= 5:
            cand5 = sub[-5:]
            dirs5 = [x["dir"] for x in cand5]
            if dirs5 in (["up", "down", "up", "down", "up"], ["down", "up", "down", "up", "down"]):
                w1, w2, w3, w4, w5 = cand5
                is_up = dirs5[0] == "up"
                rule2 = (work_p[w2["e"]] > work_p[w1["s"]]) if is_up else (work_p[w2["e"]] < work_p[w1["s"]])
                rule3 = w3["amp"] >= min(w1["amp"], w5["amp"]) * 0.99
                overlap = (min(work_p[w4["e"]], work_p[w4["s"]]) < max(work_p[w1["e"]], work_p[w1["s"]])) if is_up else \
                          (max(work_p[w4["e"]], work_p[w4["s"]]) > min(work_p[w1["e"]], work_p[w1["s"]]))
                if rule2 and rule3 and not overlap:
                    pattern = "پیش‌ران ۵ موجی (Impulse) — قوانین الیوت برقرار"
                    strongest = max(cand5, key=lambda z: z["amp"])
                    if strongest is w3:
                        sub3_children = cls.find_salient_pivots(
                            work_p[w3["s"]:w3["e"] + 1],
                            vol[w3["s"]:w3["e"] + 1],
                            max(2, child_min_bars // 2), prom_mult=1.1)
                        if len(sub3_children) >= 4:
                            three_of_three = True
                    summary = ("موج ۳ بلندترین/قوی‌ترین بخش است" +
                               (" → نشانه «موج ۳ از ۳»" if three_of_three else ""))
                else:
                    pattern = "ساختار ۵ موجی با نقض قوانین سخت"

        if pattern == "ساختار ترکیبی" and len(sub) >= 3:
            cand3 = sub[-3:]
            dirs3 = [x["dir"] for x in cand3]
            if dirs3 in (["up", "down", "up"], ["down", "up", "down"]):
                a, b, c = cand3
                if a["amp"] > 1e-9 and (b["amp"] / a["amp"]) > 0.72:
                    pattern = "اصلاح فلت/منتظم ABC (Flat)"
                else:
                    pattern = "اصلاح زیگزاگ ABC (Zigzag)"
                summary = "ساختار سه‌موجی اصلاحی"

        if pattern == "ساختار ترکیبی" and len(sub) >= 5:
            cand5 = sub[-5:]
            amps = [x["amp"] for x in cand5]
            dirs5 = [x["dir"] for x in cand5]
            if dirs5 in (["up", "down", "up", "down", "up"], ["down", "up", "down", "up", "down"]):
                if amps[0] >= amps[2] >= amps[4] * 0.8 and amps[1] >= amps[3] * 0.8:
                    pattern = "مثلث همگرا ABCDE (Triangle)"
                    summary = "نوسان متناوب با دامنه کاهنده"

        if pattern == "ساختار ترکیبی" and len(sub) >= 3:
            pattern = "ساختار پیچیده / WXY (Complex)"
            summary = "ترکیب چند اصلاح متوالی"

        return {
            "pattern": pattern,
            "sub_count": len(sub),
            "sub_waves": sub,
            "summary": summary or "ساختار داخلی موج",
            "three_of_three": three_of_three,
        }

    @staticmethod
    def detect_bos_choch(pivots, work_p):
        """تشخیص BOS (ادامه ساختار) و CHoCH (شکست ساختار/تغییر کاراکتر)."""
        if len(pivots) < 4:
            return []
        events = []
        highs = [(int(idx), work_p[idx]) for idx, typ in pivots if typ == "H"]
        lows = [(int(idx), work_p[idx]) for idx, typ in pivots if typ == "L"]

        # BOS: سقف بالاتر از سقف قبلی در ساختار صعودی یا کف پایین‌تر
        for i in range(1, len(pivots)):
            idx, typ = pivots[i]
            idx = int(idx)
            if typ == "H":
                prev_h = [h for h in highs if h[0] < idx]
                if prev_h and work_p[idx] > max(x[1] for x in prev_h):
                    events.append({"idx": idx, "type": "BOS_up", "label": "BOS ↑"})
            else:
                prev_l = [l for l in lows if l[0] < idx]
                if prev_l and work_p[idx] < min(x[1] for x in prev_l):
                    events.append({"idx": idx, "type": "BOS_down", "label": "BOS ↓"})
        return events

    @staticmethod
    def compute_volume_profile(close, volume, s, e, bins=24):
        """پروفایل حجم / زمان-قیمت برای بازه [s, e]."""
        s, e = int(s), int(e)
        seg_p = close[s:e + 1]
        if len(seg_p) < 5:
            return None
        if volume is not None and len(volume) >= e + 1:
            w = np.maximum(volume[s:e + 1].astype(float), 0.0)
        else:
            w = np.ones(len(seg_p), dtype=float)
        if np.sum(w) <= 0:
            return None
        lo, hi = float(np.nanmin(seg_p)), float(np.nanmax(seg_p))
        if hi <= lo:
            return None
        hist, edges = np.histogram(seg_p, bins=bins, range=(lo, hi), weights=w)
        if np.sum(hist) <= 0:
            return None
        poc_idx = int(np.argmax(hist))
        poc = 0.5 * (edges[poc_idx] + edges[poc_idx + 1])
        target_vol = 0.70 * float(np.sum(hist))
        acc = hist[poc_idx]
        lo_i = hi_i = poc_idx
        while acc < target_vol and (lo_i > 0 or hi_i < bins - 1):
            left_v = hist[lo_i - 1] if lo_i > 0 else -1
            right_v = hist[hi_i + 1] if hi_i < bins - 1 else -1
            if right_v >= left_v:
                hi_i += 1
                acc += max(right_v, 0)
            else:
                lo_i -= 1
                acc += max(left_v, 0)
        val = float(edges[lo_i])
        vah = float(edges[hi_i + 1])
        return {"poc": float(poc), "val": val, "vah": vah, "hist": hist, "edges": edges}

    @staticmethod
    def detect_range_box(close, work_p, vol):
        n = len(work_p)
        if n < 40:
            return None
        window = int(min(max(40, n // 6), 120))
        seg = work_p[-window:]
        hi_w = float(np.percentile(seg, 92))
        lo_w = float(np.percentile(seg, 8))
        width = hi_w - lo_w
        med_v = float(np.nanmedian(vol[-window:]))
        net = abs(work_p[-1] - work_p[-window])
        if width < max(0.16, med_v * np.sqrt(window) * 1.1) and net < 0.38 * max(width, 1e-6):
            return {
                "s": n - window, "e": n - 1,
                "hi": float(np.exp(hi_w)), "lo": float(np.exp(lo_w)),
                "mid": float(np.exp(0.5 * (hi_w + lo_w))),
            }
        return None

    # --------------------------------------------------------
    #  آماده‌سازی و تحلیل کامل
    # --------------------------------------------------------
    @classmethod
    def _prepare(cls, df, time_col, close_col, open_col="", high_col="", low_col="", volume_col=""):
        data = df.copy()
        data["_close"] = pd.to_numeric(data[close_col], errors="coerce")
        data = data.dropna(subset=["_close"]).reset_index(drop=True)
        if len(data) < 20:
            raise ValueError("حداقل ۲۰ سطر معتبر نیاز است.")

        data, t_labels, time_info = sort_by_time_with_info(data, time_col)

        has_ohlc = False
        open_p = high_p = low_p = None
        if (open_col and high_col and low_col
                and open_col in data.columns
                and high_col in data.columns
                and low_col in data.columns):
            data["_open"] = pd.to_numeric(data[open_col], errors="coerce")
            data["_high"] = pd.to_numeric(data[high_col], errors="coerce")
            data["_low"] = pd.to_numeric(data[low_col], errors="coerce")
            if data[["_open", "_high", "_low"]].notna().all(axis=1).mean() >= 0.7:
                data[["_open", "_high", "_low"]] = data[["_open", "_high", "_low"]].ffill().bfill()
                has_ohlc = True
                open_p = data["_open"].to_numpy(float)
                high_p = data["_high"].to_numpy(float)
                low_p = data["_low"].to_numpy(float)

        close = data["_close"].to_numpy(dtype=float)
        volume = None
        if volume_col and volume_col in data.columns:
            vol_series = pd.to_numeric(data[volume_col], errors="coerce")
            if vol_series.notna().mean() >= 0.7:
                volume = vol_series.ffill().bfill().to_numpy(dtype=float)

        return data, t_labels, time_info, close, open_p, high_p, low_p, has_ohlc, volume

    @classmethod
    def auto_configure(cls, df, time_col, close_col, open_col="", high_col="", low_col="", volume_col=""):
        data, t_labels, time_info, close, open_p, high_p, low_p, has_ohlc, volume = cls._prepare(
            df, time_col, close_col, open_col, high_col, low_col, volume_col)
        n = len(close)
        valid = close[np.isfinite(close) & (close > 0)]
        scale = "log" if np.max(valid) / max(np.min(valid), 1e-9) >= 1.55 else "linear"
        atr_window = int(np.clip(round(np.sqrt(n) / 3.0), 12, 24)) if n > 1000 else 14
        ms = cls.compute_market_microstructure(close, open_p, high_p, low_p, volume, window=atr_window)
        med_vol_pct = (np.exp(float(np.nanmedian(ms["vol"]))) - 1.0) * 100.0
        locked_count = int(np.sum(ms["locked"]))
        return {
            "atr_window": atr_window,
            "scale_mode": scale,
            "median_daily_vol_pct": round(med_vol_pct, 2),
            "locked_count": locked_count,
        }

    def analyze(self, df, time_col, close_col, open_col="", high_col="", low_col="",
                volume_col="", scale_mode="auto", atr_window=14, sens=1.0):
        data, t_labels, time_info, close, open_p, high_p, low_p, has_ohlc, volume = self._prepare(
            df, time_col, close_col, open_col, high_col, low_col, volume_col)
        n = len(close)
        used_scale = self.choose_scale(close, scale_mode)

        ms = self.compute_market_microstructure(close, open_p, high_p, low_p, volume, window=atr_window)
        work_p = ms["work_p"]
        vol = ms["vol"]
        med_vol_pct = (np.exp(float(np.nanmedian(vol))) - 1.0) * 100.0

        sens = float(np.clip(sens, 0.4, 2.5))
        prom_mult = 2.0 * sens
        min_bars = int(np.clip(round(np.sqrt(n) / 6.5 * sens), 4, 30))

        pivots = self.find_salient_pivots(work_p, vol, min_bars, prom_mult=prom_mult)
        swings = self.make_swings(pivots, work_p, vol, close)
        swings, sharp_speed = self.classify_swings(swings, vol, med_vol_pct)

        # ساخت کانال و چرخه کپی‌شده موازی
        for idx, sw in enumerate(swings):
            sw["start_time"] = t_labels[int(sw["s"])]
            sw["end_time"] = t_labels[int(sw["e"])]
            ch = self.build_channel(sw, work_p, vol)
            sw["channel"] = ch
            if ch is not None:
                lifecycle = self.propagate_channel_and_shifts(
                    ch, sw, work_p, vol,
                    volume=volume,
                    locked=ms["locked"], unlock=ms["unlock"],
                    rvol=ms["rvol"], clv=ms["clv"],
                    queue_score=ms["queue_score"],
                    n=n, proj_bars=28)
                sw["breakout"] = lifecycle
            else:
                sw["breakout"] = None
            sw["fib"] = self.build_local_fib(sw, work_p, swings, n)

        # انتخاب کانال/ساختار فعال (آخرین کانال درگیر با قیمت جاری یا شکسته‌شده اخیر)
        active_swing = None
        for sw in reversed(swings):
            brk = sw.get("breakout")
            if not brk:
                continue
            # اگر سالم است و تازه است یا کانال کپی‌شده فعال دارد
            if brk["state"] in ("intact", "fakeout"):
                ch = sw.get("channel")
                if ch:
                    last_anchor = max(ch["anchor_lo"][0], ch["anchor_hi"][0])
                    if n - 1 - last_anchor <= 90:
                        active_swing = sw
                        break
            elif brk.get("shifted_channels"):
                # کانال کپی‌شده فعال در انتهای داده
                last_sh = brk["shifted_channels"][-1]
                if last_sh.get("active") and (n - 1 - last_sh["s"] <= 90):
                    active_swing = sw
                    break
        if active_swing is None and swings:
            active_swing = swings[-1]

        fib_global = self.select_global_fib(swings, work_p, vol, n)
        macro_fib = self.build_macro_fib_zones(close, work_p, n)
        range_box = self.detect_range_box(close, work_p, vol)
        bos_choch = self.detect_bos_choch(pivots, work_p)

        # پروفایل حجم برای کانال فعال/انتخابی (پیش‌فرض ۱۲۰ کندل آخر)
        vol_profile = self.compute_volume_profile(close, volume, max(0, n - 120), n - 1, bins=24)

        boundaries = sorted(set([0, n - 1] + [int(sw["s"]) for sw in swings] + [int(sw["e"]) for sw in swings]))

        # بافت کلان (هفتگی) برای خلاصه
        weekly_trend_text = ""
        try:
            if time_info.get("method") == "datetime":
                idx_dt = pd.to_datetime(pd.Series(t_labels), errors="coerce")
                ser = pd.Series(data["_close"].to_numpy(dtype=float), index=idx_dt).dropna()
                if len(ser) >= 8:
                    df_w = ser.resample("W").last().dropna()
                    if len(df_w) >= 8:
                        wc = df_w.to_numpy()
                        weekly_trend_text = "صعودی" if wc[-1] > wc[0] else "نزولی"
        except Exception:
            pass

        return {
            "data": data, "t_labels": t_labels, "close": close,
            "work_p": work_p, "vol": vol,
            "volume": volume, "has_ohlc": has_ohlc, "used_scale": used_scale,
            "ms": ms,
            "swings": swings,
            "active_swing": active_swing,
            "fib": fib_global,
            "macro_fib": macro_fib,
            "range_box": range_box,
            "vol_profile": vol_profile,
            "bos_choch": bos_choch,
            "boundaries": boundaries,
            "time_info": time_info,
            "n": n,
            "min_bars": min_bars,
            "prom_mult": round(prom_mult, 2),
            "sharp_speed_pct": round(sharp_speed, 2),
            "median_daily_vol_pct": round(med_vol_pct, 2),
            "weekly_context": weekly_trend_text,
        }


# ============================================================
#  GUI
# ============================================================
class ChartEyeApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("تحلیل‌گر چشمی حرفه‌ای — کانال کپی/پیست موازی، حجم و صف، فیب ناحیه‌ای، BOS/CHoCH")
        self.geometry("1540x960")
        self.minsize(1200, 780)

        self.df = None
        self.analyzer = VisualTrendAnalyzer()
        self.last_result = None
        self.vol_col = ""

        self.selected_id = None
        self.selected_category = None
        self._syncing = False
        self.view_xlim = None
        self.view_ylim = None

        self._build_ui()
        self._bind_events()

    def _build_ui(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        ctrl = ttk.Frame(self, width=375, padding=8)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)
        ctrl.pack_propagate(False)

        ttk.Label(ctrl, text="۱. بارگذاری فایل", font=("Tahoma", 10, "bold")).pack(anchor="e")
        ttk.Button(ctrl, text="انتخاب CSV یا Excel", command=self.load_file).pack(fill=tk.X, pady=(3, 4))
        self.file_lbl = ttk.Label(ctrl, text="فایلی انتخاب نشده", foreground="#555555",
                                  wraplength=345, justify="right")
        self.file_lbl.pack(anchor="e", pady=(0, 6))

        ttk.Label(ctrl, text="۲. ستون‌ها", font=("Tahoma", 10, "bold")).pack(anchor="e", pady=(2, 2))
        self.col_vars = {k: tk.StringVar() for k in ("time", "close", "open", "high", "low", "volume")}
        self.col_combos = {}
        for key, text in [("time", "زمان/تاریخ:"), ("close", "قیمت پایانی:"),
                          ("open", "Open:"), ("high", "High:"), ("low", "Low:"), ("volume", "حجم:")]:
            row = ttk.Frame(ctrl); row.pack(fill=tk.X, pady=1)
            cb = ttk.Combobox(row, textvariable=self.col_vars[key], state="readonly", width=18)
            cb.pack(side=tk.LEFT, fill=tk.X, expand=True)
            ttk.Label(row, text=text, width=13, anchor="e").pack(side=tk.RIGHT)
            self.col_combos[key] = cb

        ttk.Button(ctrl, text="بازتنظیم خودکار", command=self._auto_configure).pack(fill=tk.X, pady=(4, 0))

        ttk.Separator(ctrl, orient="horizontal").pack(fill=tk.X, pady=6)
        ttk.Label(ctrl, text="۳. تنظیمات", font=("Tahoma", 10, "bold")).pack(anchor="e")

        self.scale_var = tk.StringVar(value="auto")
        r = ttk.Frame(ctrl); r.pack(fill=tk.X, pady=2)
        ttk.Combobox(r, textvariable=self.scale_var, values=["auto", "log", "linear"],
                     state="readonly", width=10).pack(side=tk.LEFT)
        ttk.Label(r, text="مقیاس محور قیمت:").pack(side=tk.RIGHT)

        self.chart_type = tk.StringVar(value="کندل (اگر OHLC)")
        r = ttk.Frame(ctrl); r.pack(fill=tk.X, pady=2)
        ttk.Combobox(r, textvariable=self.chart_type, state="readonly", width=18,
                     values=["کندل (اگر OHLC)", "خطی (قیمت)"]).pack(side=tk.LEFT)
        ttk.Label(r, text="نوع نمودار:").pack(side=tk.RIGHT)

        self.sens_var = tk.DoubleVar(value=1.0)
        self._add_slider(ctrl, "حساسیت موج (کمتر=موج بیشتر):", self.sens_var, 0.5, 2.0, 0.1)
        self.atr_win_var = tk.IntVar(value=14)
        self._add_slider(ctrl, "پنجره نوسان ATR:", self.atr_win_var, 5, 40, 1)

        ttk.Separator(ctrl, orient="horizontal").pack(fill=tk.X, pady=5)
        ttk.Label(ctrl, text="لایه‌های نمای تمیز", font=("Tahoma", 9, "bold")).pack(anchor="e")
        self.show_channel = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="کانال اصلی + کانال کپی‌شده موازی", variable=self.show_channel).pack(anchor="e")
        self.show_fib = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="فیب محلی ۳ سطحی", variable=self.show_fib).pack(anchor="e")
        self.show_macro_fib = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="فیب گسترش ناحیه‌ای کلان (0 تا 6.854)", variable=self.show_macro_fib).pack(anchor="e")
        self.show_range = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="جعبه رنج اخیر", variable=self.show_range).pack(anchor="e")
        self.show_dates = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="برچسب تاریخ نقاط کلیدی", variable=self.show_dates).pack(anchor="e")
        self.show_vprofile = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="POC/VA پروفایل حجم (روی کانال فعال)", variable=self.show_vprofile).pack(anchor="e")
        self.show_children = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl, text="ریزامواج موج انتخابی (الیوت/NeoWave)", variable=self.show_children).pack(anchor="e")
        self.auto_focus = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl, text="زوم خودکار روی بخش انتخابی", variable=self.auto_focus).pack(anchor="e")

        ttk.Button(ctrl, text="▶ اجرای تحلیل", command=self.run_analysis).pack(fill=tk.X, pady=(8, 2))

        zoom_row = ttk.Frame(ctrl); zoom_row.pack(fill=tk.X, pady=2)
        ttk.Button(zoom_row, text="زوم +", command=lambda: self._zoom_xy(0.75)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(zoom_row, text="زوم −", command=lambda: self._zoom_xy(1.33)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(zoom_row, text="بازنشانی", command=self._reset_zoom).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))

        ttk.Button(ctrl, text="✕ پاک کردن هایلایت / نمای تمیز", command=self.clear_selection).pack(fill=tk.X, pady=(3, 4))

        ttk.Label(ctrl, text="۴. دسته‌بندی روندها (کلیک = هایلایت دسته)", font=("Tahoma", 9, "bold")).pack(anchor="e")
        self.cat_frame = ttk.Frame(ctrl)
        self.cat_frame.pack(fill=tk.X, pady=(2, 4))
        self.cat_buttons = {}

        ttk.Label(ctrl, text="خلاصه / روایت:", font=("Tahoma", 9, "bold")).pack(anchor="e", pady=(2, 1))
        self.summary_text = tk.Text(ctrl, height=11, wrap=tk.WORD, font=("Tahoma", 8))
        self.summary_text.pack(fill=tk.BOTH, expand=True)

        right = ttk.Frame(self, padding=5)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        chart_frame = ttk.Frame(right); chart_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.fig = plt.figure(figsize=(11.5, 7.2), dpi=100)
        self.fig.patch.set_facecolor("#ffffff")
        gs = GridSpec(3, 1, height_ratios=[5.2, 1.3, 1.2], hspace=0.08,
                      left=0.07, right=0.985, top=0.93, bottom=0.08)
        self.ax = self.fig.add_subplot(gs[0])
        self.ax_vol = self.fig.add_subplot(gs[1], sharex=self.ax)
        self.ax_rsi = self.fig.add_subplot(gs[2], sharex=self.ax)

        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, chart_frame)
        self.toolbar.update()

        table_frame = ttk.LabelFrame(right, text="جدول امواج برجسته (کلیک روی سطر = هایلایت + نمایش کانال کپی‌شده موازی)", padding=4)
        table_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(5, 0))

        cols = ("id", "type", "start", "end", "dur", "p_start", "p_end", "ret", "speed", "ch_state")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=8, selectmode="browse")
        headers = {
            "id": "#", "type": "نوع روند", "start": "شروع", "end": "پایان",
            "dur": "مدت", "p_start": "قیمت شروع", "p_end": "قیمت پایان",
            "ret": "بازده", "speed": "سرعت %/کندل", "ch_state": "وضعیت کانال/شکست/کپی موازی"
        }
        widths = {"id": 34, "type": 115, "start": 86, "end": 86, "dur": 48,
                  "p_start": 78, "p_end": 78, "ret": 68, "speed": 72, "ch_state": 265}
        for c in cols:
            self.tree.heading(c, text=headers[c])
            self.tree.column(c, width=widths[c], anchor="center")

        for code, meta in VisualTrendAnalyzer.TYPE_META.items():
            self.tree.tag_configure(code, background=meta["bg"], foreground=meta["fg"])

        sb_v = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        sb_h = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sb_v.set, xscrollcommand=sb_h.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb_v.pack(side=tk.RIGHT, fill=tk.Y)
        sb_h.pack(side=tk.BOTTOM, fill=tk.X)

    def _add_slider(self, parent, title, var, mn, mx, step):
        frame = ttk.Frame(parent); frame.pack(fill=tk.X, pady=1)
        is_int = isinstance(var, tk.IntVar)
        val_lbl = ttk.Label(frame, text="", width=6); val_lbl.pack(side=tk.LEFT)
        ttk.Label(frame, text=title, anchor="e").pack(side=tk.RIGHT)

        def upd(*_):
            v = var.get()
            val_lbl.config(text=str(int(round(v))) if is_int else f"{float(v):.1f}")

        def on_move(v):
            var.set(int(round(float(v))) if is_int else round(float(v) / step) * step)

        var.trace_add("write", upd)
        ttk.Scale(parent, from_=mn, to=mx, variable=var, command=on_move).pack(fill=tk.X, pady=(0, 2))
        upd()

    def _bind_events(self):
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.canvas.mpl_connect("button_press_event", self._on_chart_click)
        self.bind("<Escape>", lambda e: self.clear_selection())

        widget = self.canvas.get_tk_widget()
        widget.bind("<MouseWheel>", self._on_mousewheel, add="+")
        widget.bind("<Button-4>", self._on_mousewheel, add="+")
        widget.bind("<Button-5>", self._on_mousewheel, add="+")

    def _on_mousewheel(self, event):
        if self.last_result is None or self.toolbar.mode:
            return
        delta = 0
        if hasattr(event, "delta") and event.delta != 0:
            delta = 1 if event.delta > 0 else -1
        elif getattr(event, "num", None) == 4:
            delta = 1
        elif getattr(event, "num", None) == 5:
            delta = -1
        if delta == 0:
            return

        tk_w = max(self.canvas.get_tk_widget().winfo_width(), 1)
        tk_h = max(self.canvas.get_tk_widget().winfo_height(), 1)
        disp_w, disp_h = self.canvas.get_width_height()
        if disp_w <= 1 or disp_h <= 1:
            return
        x_disp = event.x * disp_w / tk_w
        y_disp = disp_h - event.y * disp_h / tk_h
        try:
            xdata, ydata = self.ax.transData.inverted().transform((x_disp, y_disp))
        except Exception:
            return
        scale = 0.82 if delta > 0 else 1.22
        self._zoom_at(xdata, ydata, scale)

    def _zoom_at(self, xdata, ydata, scale):
        if self.last_result is None or xdata is None:
            return
        n = self.last_result["n"]
        xlim = self.ax.get_xlim()
        new_l = xdata - (xdata - xlim[0]) * scale
        new_r = xdata + (xlim[1] - xdata) * scale
        new_l = max(-20, new_l)
        new_r = min(n + 35, new_r)
        if new_r - new_l < 10:
            return
        self.view_xlim = (new_l, new_r)
        ylim = self.ax.get_ylim()
        if ydata is not None:
            if self.ax.get_yscale() == "log":
                ly = np.log(max(ydata, 1e-10))
                llo = np.log(max(ylim[0], 1e-10))
                lhi = np.log(max(ylim[1], 1e-10))
                self.view_ylim = (np.exp(ly - (ly - llo) * scale),
                                  np.exp(ly + (lhi - ly) * scale))
            else:
                self.view_ylim = (ydata - (ydata - ylim[0]) * scale,
                                  ydata + (ylim[1] - ydata) * scale)
        self.ax.set_xlim(self.view_xlim)
        if self.view_ylim is not None:
            self.ax.set_ylim(self.view_ylim)
        self.canvas.draw_idle()

    def _zoom_xy(self, scale):
        if self.last_result is None:
            return
        xlim = self.ax.get_xlim()
        mid = 0.5 * (xlim[0] + xlim[1])
        ylim = self.ax.get_ylim()
        midy = np.sqrt(ylim[0] * ylim[1]) if self.ax.get_yscale() == "log" else 0.5 * (ylim[0] + ylim[1])
        self._zoom_at(mid, midy, scale)

    def _reset_zoom(self):
        if self.last_result is None:
            return
        self.view_xlim = None
        self.view_ylim = None
        self._redraw(self.last_result)

    def load_file(self):
        path = filedialog.askopenfilename(filetypes=[("Data", "*.csv *.xlsx *.xls"), ("All", "*.*")])
        if not path:
            return
        try:
            ext = os.path.splitext(path)[1].lower()
            self.df = pd.read_csv(path) if ext == ".csv" else pd.read_excel(path)
        except Exception as e:
            messagebox.showerror("خطا", str(e)); return

        cols = list(self.df.columns)
        self.file_lbl.config(text=f"{os.path.basename(path)}\n({len(self.df):,} × {len(cols)})")
        opt = [""] + cols
        for k, cb in self.col_combos.items():
            cb["values"] = cols if k in ("close", "volume") else opt

        vol_candidates = [c for c in cols if any(k in c.lower() for k in ["vol", "volume", "حجم", "tvol"])]
        self.vol_col = vol_candidates[0] if vol_candidates else ""

        lower_map = {c.lower().strip(): c for c in cols}
        self._auto_select("time", ["jalalidate", "recdate", "date", "time", "datetime", "تاریخ", "زمان"], lower_map, cols)
        self._auto_select("close", ["pl", "close", "adj close", "last", "پایانی"], lower_map, cols)
        self._auto_select("open", ["pf", "open", "اولین"], lower_map, cols)
        self._auto_select("high", ["pmax", "high", "بیشترین"], lower_map, cols)
        self._auto_select("low", ["pmin", "low", "کمترین"], lower_map, cols)
        if self.vol_col:
            self.col_vars["volume"].set(self.vol_col)
        else:
            self.col_vars["volume"].set("")

        self.update_idletasks()
        self._auto_configure()

    def _auto_select(self, key, cands, lower_map, all_cols):
        for cand in cands:
            for lc, orig in lower_map.items():
                if cand == lc or cand in lc:
                    self.col_vars[key].set(orig); return
        if key == "close" and all_cols:
            self.col_vars[key].set(all_cols[-1])

    def _auto_configure(self):
        if self.df is None:
            return
        c = self.col_vars["close"].get()
        if not c:
            return
        try:
            cfg = self.analyzer.auto_configure(
                self.df, self.col_vars["time"].get(), c,
                self.col_vars["open"].get(), self.col_vars["high"].get(),
                self.col_vars["low"].get(), self.col_vars["volume"].get())
        except Exception as e:
            self.summary_text.delete("1.0", tk.END)
            self.summary_text.insert(tk.END, f"خطا: {e}")
            return
        self.atr_win_var.set(cfg["atr_window"])
        self.scale_var.set(cfg["scale_mode"])
        self.sens_var.set(1.0)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END,
            "✓ پیکربندی خودکار:\n"
            f"• مقیاس: {'لگاریتمی' if cfg['scale_mode'] == 'log' else 'خطی'}\n"
            f"• نوسان روزانه میانه: {cfg['median_daily_vol_pct']}٪\n"
            f"• پنجره ATR: {cfg['atr_window']}\n"
            f"• کندل‌های قفل صف شناسایی‌شده: {cfg['locked_count']}\n"
            "• قانون کپی موازی کانال پس از شکست فعال است.\n"
        )

    def run_analysis(self):
        if self.df is None:
            messagebox.showwarning("خطا", "ابتدا فایل انتخاب کنید."); return
        c = self.col_vars["close"].get()
        if not c:
            messagebox.showwarning("خطا", "ستون قیمت را مشخص کنید."); return

        self.selected_id = None
        self.selected_category = None
        self.view_xlim = None
        self.view_ylim = None
        try:
            res = self.analyzer.analyze(
                self.df, self.col_vars["time"].get(), c,
                self.col_vars["open"].get(), self.col_vars["high"].get(),
                self.col_vars["low"].get(), self.col_vars["volume"].get(),
                scale_mode=self.scale_var.get(),
                atr_window=self.atr_win_var.get(),
                sens=self.sens_var.get())
            self.last_result = res
            self._populate_table(res)
            self._populate_categories(res)
            self._redraw(res)
            self._update_summary(res)
        except Exception as e:
            messagebox.showerror("خطا در تحلیل", str(e))

    def _populate_table(self, res):
        for it in self.tree.get_children():
            self.tree.delete(it)
        for sw in res["swings"]:
            brk = sw.get("breakout")
            ch = sw.get("channel")
            state = brk["label"] if brk else "بدون کانال"
            if ch and brk:
                state = f"{ch['kind_label']} | {state}"
            self.tree.insert("", tk.END, iid=str(sw["id"]), values=(
                sw["id"], sw["label"], sw["start_time"], sw["end_time"], sw["dur"],
                fmt_price(sw["start_price"]), fmt_price(sw["end_price"]),
                f"{sw['return_pct']:+.1f}%", f"{sw['speed_pct']:.2f}", state
            ), tags=(sw["code"],))

    def _populate_categories(self, res):
        for w in self.cat_frame.winfo_children():
            w.destroy()
        self.cat_buttons = {}
        counts = {k: 0 for k in VisualTrendAnalyzer.TYPE_META}
        for sw in res["swings"]:
            counts[sw["code"]] += 1

        for code in ("up_strong", "up_mild", "sideways", "down_mild", "down_strong"):
            meta = VisualTrendAnalyzer.TYPE_META[code]
            txt = f"{meta['arrow']} {meta['label']} ({counts[code]})"
            btn = tk.Button(
                self.cat_frame, text=txt, anchor="e",
                bg=meta["bg"], fg=meta["fg"],
                activebackground=meta["color"], activeforeground="white",
                relief=tk.RAISED, bd=1, font=("Tahoma", 8, "bold"),
                command=lambda c=code: self._on_category_click(c)
            )
            btn.pack(fill=tk.X, pady=1)
            self.cat_buttons[code] = btn

    def _on_tree_select(self, event=None):
        if self._syncing or self.last_result is None:
            return
        sel = self.tree.selection()
        if not sel:
            return
        try:
            self.selected_id = int(sel[0])
        except Exception:
            return
        self.selected_category = None
        self._sync_cat_buttons()
        self._redraw(self.last_result)
        self._update_summary(self.last_result)

    def _on_category_click(self, code):
        if self.last_result is None:
            return
        if self.selected_category == code:
            self.selected_category = None
            self.selected_id = None
        else:
            self.selected_category = code
            self.selected_id = None
            self._syncing = True
            try:
                self.tree.selection_remove(self.tree.selection())
            except Exception:
                pass
            self._syncing = False
        self._sync_cat_buttons()
        self._redraw(self.last_result)
        self._update_summary(self.last_result)

    def _sync_cat_buttons(self):
        for code, btn in self.cat_buttons.items():
            if self.selected_category == code:
                btn.config(relief=tk.SUNKEN, bd=3)
            else:
                btn.config(relief=tk.RAISED, bd=1)

    def _on_chart_click(self, event):
        if self.last_result is None or event.inaxes != self.ax or self.toolbar.mode:
            return
        if event.button == 3:
            self.clear_selection(); return
        if event.button != 1 or event.xdata is None:
            return
        idx = int(round(event.xdata))
        for sw in self.last_result["swings"]:
            if sw["s"] <= idx <= sw["e"]:
                self.selected_id = sw["id"]
                self.selected_category = None
                self._sync_cat_buttons()
                iid = str(sw["id"])
                if self.tree.exists(iid):
                    self._syncing = True
                    self.tree.selection_set(iid)
                    self.tree.see(iid)
                    self._syncing = False
                self._redraw(self.last_result)
                self._update_summary(self.last_result)
                return
        self.clear_selection()

    def clear_selection(self):
        self.selected_id = None
        self.selected_category = None
        self._syncing = True
        try:
            self.tree.selection_remove(self.tree.selection())
        except Exception:
            pass
        self._syncing = False
        self._sync_cat_buttons()
        if self.last_result is not None:
            self._redraw(self.last_result)
            self._update_summary(self.last_result)

    # --------------------------------------------------------
    #  رسم نمودار + پنل حجم و RSI
    # --------------------------------------------------------
    def _redraw(self, res):
        self.ax.clear()
        self.ax_vol.clear()
        self.ax_rsi.clear()

        data = res["data"]
        close = res["close"]
        n = res["n"]
        x = np.arange(n)

        selected_sw = None
        if self.selected_id is not None:
            for sw in res["swings"]:
                if sw["id"] == self.selected_id:
                    selected_sw = sw
                    break
        cat_swings = []
        if self.selected_category is not None:
            cat_swings = [sw for sw in res["swings"] if sw["code"] == self.selected_category]

        highlight_active = (selected_sw is not None) or (self.selected_category is not None)

        # ۱) فیب گسترش ناحیه‌ای کلان (باندهای رنگی افقی مثل تحلیل دستی کاربر)
        if self.show_macro_fib.get() and res["macro_fib"] is not None and not highlight_active:
            mf = res["macro_fib"]
            bands = mf["bands"]
            colors = mf["colors"]
            for i in range(len(bands) - 1):
                y0 = bands[i]["price"]
                y1 = bands[i + 1]["price"]
                col = colors[i % len(colors)]
                self.ax.axhspan(y0, y1, color=col, alpha=0.20, zorder=0)
                self.ax.text(n - 1, y1, f" {bands[i+1]['ratio']:.3g} ({fmt_price(y1)})",
                             fontsize=6.5, color="#334155", va="bottom", ha="right", zorder=2)

        # ۲) جعبه رنج اخیر
        if self.show_range.get() and res["range_box"] is not None and not highlight_active:
            rb = res["range_box"]
            s, e = int(rb["s"]), int(rb["e"])
            lo, hi = rb["lo"], rb["hi"]
            rect = Rectangle((s, lo), max(e - s, 1), max(hi - lo, 1e-9),
                             facecolor="#e2e8f0", edgecolor="#64748b",
                             linewidth=0.9, linestyle="--", alpha=0.45, zorder=1)
            self.ax.add_patch(rect)

        # ۳) پس‌زمینه و هایلایت
        if not highlight_active:
            for sw in res["swings"]:
                self.ax.axvspan(int(sw["s"]), int(sw["e"]), color=sw["color"], alpha=0.03, zorder=0)

        if selected_sw is not None:
            s, e = int(selected_sw["s"]), int(selected_sw["e"])
            if s > 0:
                self.ax.axvspan(0, s, color="#ffffff", alpha=0.35, zorder=1.5)
            if e < n - 1:
                self.ax.axvspan(e, n - 1, color="#ffffff", alpha=0.35, zorder=1.5)
            self.ax.axvspan(s, e, color=selected_sw["color"], alpha=0.10, zorder=1.6)
        elif cat_swings:
            self.ax.axvspan(0, n - 1, color="#ffffff", alpha=0.38, zorder=1.5)
            for sw in cat_swings:
                self.ax.axvspan(int(sw["s"]), int(sw["e"]), color=sw["color"], alpha=0.18, zorder=1.6)

        # ۴) قیمت یا کندل
        use_candles = (self.chart_type.get() == "کندل (اگر OHLC)" and res["has_ohlc"])
        if use_candles:
            op = data["_open"].to_numpy()
            hi = data["_high"].to_numpy()
            lo = data["_low"].to_numpy()
            up_col, dn_col = "#16a34a", "#dc2626"
            wick_segs = np.empty((n, 2, 2))
            wick_segs[:, 0, 0] = x; wick_segs[:, 0, 1] = lo
            wick_segs[:, 1, 0] = x; wick_segs[:, 1, 1] = hi
            wick_colors = [up_col if close[i] >= op[i] else dn_col for i in range(n)]
            lw = 0.45 if n > 1200 else (0.7 if n > 600 else 0.95)
            self.ax.add_collection(LineCollection(wick_segs, colors=wick_colors, linewidths=lw, zorder=2))
            body_w = 0.72 if n <= 500 else (0.55 if n <= 1500 else 0.4)
            rects, bcolors = [], []
            for i in range(n):
                bb = min(op[i], close[i])
                bh = max(abs(close[i] - op[i]), 1e-9)
                rects.append(Rectangle((i - body_w / 2, bb), body_w, bh))
                bcolors.append(up_col if close[i] >= op[i] else dn_col)
            self.ax.add_collection(PatchCollection(rects, facecolors=bcolors, edgecolors=bcolors,
                                                   linewidths=0.25, zorder=3))
            price_low_arr, price_high_arr = lo, hi
        else:
            self.ax.plot(x, close, color="#1f2937", linewidth=0.9, zorder=2)
            price_low_arr, price_high_arr = close, close

        # ۵) کانال اصلی + کانال‌های کپی‌شده موازی
        if selected_sw is not None:
            self._draw_swing_channels_and_fib(selected_sw, res, strong=True)
            if self.show_children.get():
                nested = self.analyzer.analyze_nested_structure(
                    selected_sw, res["work_p"], res["vol"], res["close"])
                if nested and nested.get("sub_waves"):
                    for sub in nested["sub_waves"]:
                        col = "#059669" if sub["dir"] == "up" else "#dc2626"
                        s_sub, e_sub = int(sub["s"]), int(sub["e"])
                        self.ax.plot([s_sub, e_sub],
                                     [close[s_sub], close[e_sub]],
                                     color=col, linewidth=1.0, linestyle=":", alpha=0.75, zorder=5)
        elif cat_swings:
            for sw in cat_swings:
                self._draw_swing_channels_and_fib(sw, res, strong=False)
        else:
            target_sw = res["active_swing"]
            if target_sw is not None:
                self._draw_swing_channels_and_fib(target_sw, res, strong=True)
            if res["fib"] is not None and self.show_fib.get():
                self._draw_fib_lines(res["fib"], fcol="#0284c7", strong=True)

        # ۶) پروفایل حجم POC/VA روی کانال فعال یا بازه اخیر
        if self.show_vprofile.get() and res["vol_profile"] is not None and not highlight_active:
            vp = res["vol_profile"]
            for lvl, lbl, col in [(vp["poc"], "POC", "#d97706"),
                                  (vp["vah"], "VAH", "#64748b"),
                                  (vp["val"], "VAL", "#64748b")]:
                self.ax.axhline(lvl, color=col, linestyle=":", linewidth=0.9, alpha=0.7, zorder=3)
                self.ax.text(2, lvl, f" {lbl}: {fmt_price(lvl)}", fontsize=6.5,
                             color=col, va="bottom", ha="left")

        # ۷) BOS/CHoCH روی نقاط کلیدی
        if not highlight_active and res["bos_choch"]:
            for ev in res["bos_choch"][-6:]:
                idx = ev["idx"]
                if 0 <= idx < n:
                    col = "#16a34a" if "up" in ev["type"] else "#dc2626"
                    self.ax.scatter([idx], [close[idx]], s=26, marker="^" if "up" in ev["type"] else "v",
                                    color=col, edgecolors="white", linewidths=0.5, zorder=6)

        # ۸) تاریخ‌های کلیدی
        if self.show_dates.get() and not highlight_active:
            key_idxs = sorted(set([0, n - 1, int(np.argmax(close)), int(np.argmin(close))]))
            if len(key_idxs) > 5:
                key_idxs = key_idxs[:5]
            for idx in key_idxs:
                if 0 <= idx < n:
                    self.ax.axvline(idx, color="#94a3b8", linestyle=":", linewidth=0.6, alpha=0.4, zorder=1)

        # ۹) محور قیمت
        is_log = (res["used_scale"] == "log")
        self.ax.set_yscale("log" if is_log else "linear")
        self.ax.yaxis.set_major_formatter(FuncFormatter(format_price_axis))
        self.ax.yaxis.set_major_locator(SmartPriceLocator(is_log=is_log))
        self.ax.yaxis.set_minor_locator(NullLocator())

        # ۱۰) پنل حجم
        vol = res["volume"]
        if vol is not None:
            vcol = ["#16a34a" if close[i] >= (data["_open"].iloc[i] if res["has_ohlc"] else close[i - 1] if i > 0 else close[i]) else "#dc2626"
                    for i in range(n)]
            self.ax_vol.bar(x, vol, color=vcol, width=0.7, alpha=0.65)
            if res["ms"]["vol_sma9"] is not None:
                self.ax_vol.plot(x, res["ms"]["vol_sma9"], color="#2563eb", linewidth=1.0, label="SMA9")
            self.ax_vol.set_ylabel("حجم", fontsize=8)
            self.ax_vol.tick_params(labelbottom=False, labelsize=7)
            self.ax_vol.grid(True, linestyle="--", alpha=0.15)
        else:
            self.ax_vol.text(0.5, 0.5, "ستون حجم انتخاب نشده", transform=self.ax_vol.transAxes,
                             ha="center", va="center", fontsize=9, color="#64748b")
            self.ax_vol.set_xticks([])
            self.ax_vol.set_yticks([])

        # ۱۱) پنل RSI
        rsi = res["ms"]["rsi14"]
        self.ax_rsi.plot(x, rsi, color="#7c3aed", linewidth=0.9)
        self.ax_rsi.axhline(70, color="#dc2626", linestyle="--", linewidth=0.6, alpha=0.6)
        self.ax_rsi.axhline(30, color="#16a34a", linestyle="--", linewidth=0.6, alpha=0.6)
        self.ax_rsi.set_ylim(0, 100)
        self.ax_rsi.set_ylabel("RSI14", fontsize=8)
        self.ax_rsi.tick_params(labelsize=7)
        self.ax_rsi.grid(True, linestyle="--", alpha=0.15)

        # محور X مشترک
        t_labels = res["t_labels"]
        def fmt_x(xv, pos):
            idx = int(round(xv))
            if 0 <= idx < len(t_labels):
                return t_labels[idx]
            return ""
        self.ax_rsi.xaxis.set_major_locator(WaveDateLocator(res["boundaries"], max_ticks=8))
        self.ax_rsi.xaxis.set_major_formatter(FuncFormatter(fmt_x))
        plt.setp(self.ax_rsi.get_xticklabels(), rotation=30, ha="right", fontsize=7.5)

        # محدوده‌ها
        if self.view_xlim is not None:
            xl = self.view_xlim
        elif selected_sw is not None and self.auto_focus.get():
            pad = max(8, int(selected_sw["dur"] * 0.35))
            xl = (max(-5, selected_sw["s"] - pad), min(n + 32, selected_sw["e"] + pad))
        else:
            xl = (-5, n + 32)
        self.ax.set_xlim(xl)

        i0 = max(0, int(np.floor(xl[0])))
        i1 = min(n - 1, int(np.ceil(xl[1])))
        if i1 >= i0:
            vis_low = float(np.nanmin(price_low_arr[i0:i1 + 1]))
            vis_high = float(np.nanmax(price_high_arr[i0:i1 + 1]))
        else:
            vis_low, vis_high = float(np.nanmin(close)), float(np.nanmax(close))
        vis_low = max(vis_low, 1e-6)

        if self.view_ylim is not None and self.view_xlim is not None:
            yl = self.view_ylim
        else:
            if is_log:
                yl = (vis_low * 0.85, vis_high * 1.20)
            else:
                span = max(vis_high - vis_low, 1e-6)
                yl = (vis_low - 0.06 * span, vis_high + 0.10 * span)
        self.ax.set_ylim(yl)

        scale_fa = "لگاریتمی" if is_log else "خطی"
        if selected_sw is not None:
            brk = selected_sw.get("breakout")
            brk_txt = brk["label"] if brk else ""
            title = (f"هایلایت موج #{selected_sw['id']} ({selected_sw['label']}) | "
                     f"{selected_sw['start_time']} → {selected_sw['end_time']} | "
                     f"{selected_sw['return_pct']:+.1f}٪ | {brk_txt}")
        elif self.selected_category is not None:
            m = VisualTrendAnalyzer.TYPE_META[self.selected_category]
            title = f"هایلایت دسته «{m['label']}» ({len(cat_swings)} موج) | کلیک راست/Esc = بازگشت"
        else:
            title = (f"تحلیل چشمی تمیز + کانال کپی موازی | مقیاس: {scale_fa} | "
                     f"امواج: {len(res['swings'])} | کلیک روی جدول/دسته/نمودار = هایلایت")
        self.ax.set_title(title, fontsize=9.4)
        self.ax.grid(True, linestyle="--", alpha=0.18)
        self.ax.tick_params(labelbottom=False)

        self.canvas.draw_idle()

    def _draw_swing_channels_and_fib(self, sw, res, strong=True):
        ch = sw.get("channel")
        brk = sw.get("breakout")
        fib = sw.get("fib")
        n = res["n"]
        close = res["close"]

        if self.show_channel.get() and ch is not None:
            s, e = int(ch["s"]), int(ch["e"])
            if ch["kind"] == "box":
                x_ch = np.arange(s, e + 1, dtype=float)
                lo_w, hi_w = ch["b_lo"], ch["b_hi"]
                col = "#64748b"
                alpha = 0.85 if strong else 0.45
                self.ax.plot(x_ch, np.full_like(x_ch, np.exp(hi_w)), color=col,
                             linestyle="--", linewidth=1.3 if strong else 0.8, alpha=alpha, zorder=5)
                self.ax.plot(x_ch, np.full_like(x_ch, np.exp(lo_w)), color=col,
                             linestyle="--", linewidth=1.3 if strong else 0.8, alpha=alpha, zorder=5)
            else:
                # کانال اصلی تا نقطه شکست (اگر شکسته) یا تا انتهای موج/جاری
                orig_end = e
                if brk and brk.get("break_idx") is not None:
                    orig_end = min(n - 1, int(brk["break_idx"]))
                x_ch = np.arange(s, orig_end + 1, dtype=float)
                m_u, b_u = ch["m_upper"], ch["b_upper"]
                m_l, b_l = ch["m_lower"], ch["b_lower"]
                y_u = np.exp(m_u * x_ch + b_u)
                y_l = np.exp(m_l * x_ch + b_l)

                if ch["kind"] == "true_channel":
                    col = "#2563eb" if sw["direction"] == "up" else "#dc2626"
                elif ch["kind"] in ("wedge", "broadening"):
                    col = "#7c3aed"
                else:
                    col = "#475569"
                lw = 1.4 if strong else 0.8
                alpha = 0.90 if strong else 0.45
                self.ax.plot(x_ch, y_u, color=col, linestyle="--", linewidth=lw, alpha=alpha, zorder=5)
                self.ax.plot(x_ch, y_l, color=col, linestyle="--", linewidth=lw, alpha=alpha, zorder=5)
                self.ax.fill_between(x_ch, np.minimum(y_l, y_u), np.maximum(y_l, y_u),
                                     color=col, alpha=0.06 if strong else 0.03, zorder=2)
                if ch.get("anchor_lo"):
                    self.ax.scatter([int(ch["anchor_lo"][0])], [ch["anchor_lo"][1]],
                                    s=24 if strong else 14, color=col, edgecolors="white", zorder=6)
                if ch.get("anchor_hi"):
                    self.ax.scatter([int(ch["anchor_hi"][0])], [ch["anchor_hi"][1]],
                                    s=24 if strong else 14, color=col, edgecolors="white", zorder=6)

                # علامت شکست + هدف Measured Move
                if brk and brk.get("break_idx") is not None:
                    bi = min(int(brk["break_idx"]), n - 1)
                    self.ax.scatter([bi], [close[bi]], s=75 if strong else 40, marker="X",
                                    color="#9333ea", edgecolors="white", linewidths=0.9, zorder=8)
                    if strong and brk.get("target"):
                        t_end = min(n + 28, bi + max(15, (e - s) // 2))
                        self.ax.hlines(brk["target"], bi, t_end, colors="#9333ea",
                                       linestyles=":", linewidth=1.1, alpha=0.85, zorder=6)
                        self.ax.text(t_end, brk["target"], f" هدف: {fmt_price(brk['target'])}",
                                     fontsize=7, color="#6d28d9", va="center", ha="right")

                # >>> کانال‌های کپی‌شده موازی (قانون دستی کاربر) <<<
                if brk and brk.get("shifted_channels"):
                    for k_sh, sh in enumerate(brk["shifted_channels"]):
                        s_sh = int(sh["s"])
                        e_sh = min(n - 1, int(sh["e"]))
                        proj = int(sh.get("proj_bars", 0)) if sh.get("active") else 0
                        end_plot = min(n - 1 + proj, e_sh + proj)
                        x_sh = np.arange(s_sh, end_plot + 1, dtype=float)
                        y_sh_u = np.exp(sh["m"] * x_sh + sh["b_hi"])
                        y_sh_l = np.exp(sh["m"] * x_sh + sh["b_lo"])
                        sh_col = "#0891b2" if sh["b_hi"] >= ch["b_hi"] else "#d97706"
                        lw_sh = 1.3 if strong else 0.8
                        alpha_sh = 0.9 if strong else 0.45
                        self.ax.plot(x_sh, y_sh_u, color=sh_col, linestyle="-",
                                     linewidth=lw_sh, alpha=alpha_sh, zorder=5)
                        self.ax.plot(x_sh, y_sh_l, color=sh_col, linestyle="-",
                                     linewidth=lw_sh, alpha=alpha_sh, zorder=5)
                        # امتداد آینده‌نگر خط‌چین
                        if proj > 0:
                            x_fut = np.arange(n - 1, end_plot + 1, dtype=float)
                            if len(x_fut) > 1:
                                self.ax.plot(x_fut, np.exp(sh["m"] * x_fut + sh["b_hi"]),
                                             color=sh_col, linestyle=":", linewidth=lw_sh, alpha=0.55, zorder=4)
                                self.ax.plot(x_fut, np.exp(sh["m"] * x_fut + sh["b_lo"]),
                                             color=sh_col, linestyle=":", linewidth=lw_sh, alpha=0.55, zorder=4)
                                self.ax.fill_between(x_fut,
                                                     np.exp(sh["m"] * x_fut + sh["b_lo"]),
                                                     np.exp(sh["m"] * x_fut + sh["b_hi"]),
                                                     color=sh_col, alpha=0.05, zorder=1)
                        if strong and k_sh == 0:
                            mid_x = 0.5 * (s_sh + max(e_sh, min(n - 1, s_sh + 20)))
                            mid_y = np.exp(sh["m"] * mid_x + 0.5 * (sh["b_lo"] + sh["b_hi"]))
                            lbl = "کپی موازی بالا" if sh["b_hi"] > ch["b_hi"] else "کپی موازی پایین"
                            self.ax.annotate(lbl, xy=(mid_x, mid_y), xytext=(0, 8),
                                             textcoords="offset points", ha="center",
                                             fontsize=7, color=sh_col, fontweight="bold",
                                             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=sh_col, alpha=0.8),
                                             zorder=7)

        if self.show_fib.get() and fib is not None:
            self._draw_fib_lines(fib, fcol="#0284c7", strong=strong)

    def _draw_fib_lines(self, fib, fcol="#0284c7", strong=True):
        xs = int(fib["s"])
        xe = int(fib["e"])
        ret_end = int(fib.get("ret_end", xe))
        x_start = min(xs, xe)
        x_end = max(ret_end, xe)

        if strong:
            self.ax.axvline(xs, color=fcol, linestyle=":", linewidth=0.8, alpha=0.5, zorder=2)
            self.ax.axvline(xe, color=fcol, linestyle=":", linewidth=0.8, alpha=0.5, zorder=2)

        for lv in fib["levels"]:
            self.ax.plot([x_start, x_end], [lv["price"], lv["price"]],
                         color=fcol, linestyle="-.", linewidth=0.9 if strong else 0.6,
                         alpha=0.75 if strong else 0.4, zorder=4)
            if strong and abs(lv["ratio"] - 0.618) < 1e-6:
                self.ax.text(x_end, lv["price"],
                             f"  0.618 ({fmt_price(lv['price'])})",
                             fontsize=7.2, color=fcol, va="center", alpha=0.95)
            elif strong and abs(lv["ratio"] - 0.5) < 1e-6:
                self.ax.text(x_end, lv["price"],
                             f"  0.5 ({fmt_price(lv['price'])})",
                             fontsize=7.0, color=fcol, va="center", alpha=0.8)

    def _update_summary(self, res):
        self.summary_text.delete("1.0", tk.END)
        lines = []
        ti = res["time_info"]
        if ti.get("time_col_valid"):
            omap = {"ascending": "قدیم→جدید (بدون تغییر)",
                    "descending": "جدید→قدیم (معکوس شد ✓)",
                    "mixed": "نامنظم (مرتب شد)", "unknown": "?"}
            lines.append(f"ترتیب اصلی: {omap.get(ti['original_order'], '')}")
            lines.append(f"بازه: {res['t_labels'][0]} ← {res['t_labels'][-1]}")
        lines.append(f"مقیاس: {'لگاریتمی' if res['used_scale'] == 'log' else 'خطی'}")
        lines.append(f"آستانه شارپ: ≥ {res['sharp_speed_pct']}٪/کندل (نوسان روزانه {res['median_daily_vol_pct']}٪)")
        lines.append(f"تعداد امواج: {len(res['swings'])} | کندل قفل صف: {int(np.sum(res['ms']['locked']))}")

        counts = {k: 0 for k in VisualTrendAnalyzer.TYPE_META}
        for sw in res["swings"]:
            counts[sw["code"]] += 1
        lines.append("\n■ توزیع ۵ دسته:")
        for code in ("up_strong", "up_mild", "sideways", "down_mild", "down_strong"):
            m = VisualTrendAnalyzer.TYPE_META[code]
            lines.append(f"  {m['arrow']} {m['label']}: {counts[code]}")

        target_sw = None
        if self.selected_id is not None:
            for sw in res["swings"]:
                if sw["id"] == self.selected_id:
                    target_sw = sw
                    break
        elif res["active_swing"] is not None:
            target_sw = res["active_swing"]

        if target_sw is not None:
            lines.append(f"\n■ موج مرجع #{target_sw['id']} ({target_sw['label']}):")
            lines.append(f"  {target_sw['start_time']} → {target_sw['end_time']} | {target_sw['dur']} کندل")
            lines.append(f"  قیمت: {fmt_price(target_sw['start_price'])} → {fmt_price(target_sw['end_price'])} ({target_sw['return_pct']:+.1f}٪)")
            ch = target_sw.get("channel")
            if ch:
                lines.append(f"  ساختار: {ch['kind_label']}")
                if ch["kind"] == "true_channel":
                    lines.append(f"  تماس‌ها: سقف={ch['touch_hi']} | کف={ch['touch_lo']} | containment={ch['containment']*100:.0f}٪")
                    lines.append(f"  شیب: {ch['m']*100:+.2f}٪/کندل | عرض: {ch['width']*100:.1f}٪ لگاریتمی")
            brk = target_sw.get("breakout")
            if brk:
                lines.append(f"  وضعیت: {brk['label']}")
                if brk.get("copied_rule_text"):
                    lines.append(f"  قانون کپی موازی: {brk['copied_rule_text']}")
                if brk.get("target"):
                    lines.append(f"  هدف Measured Move: {fmt_price(brk['target'])}")
                if brk.get("shifted_channels"):
                    for sh in brk["shifted_channels"]:
                        st = "فعال/در حال حرکت" if sh["active"] else "شکسته"
                        lines.append(f"   • کانال کپی‌شده [{sh['s']}..{sh['e']}] ({st}) | "
                                     f"شیب {sh['m']*100:+.2f}٪ | عرض {sh['width']*100:.1f}٪")

        if res["range_box"] is not None:
            rb = res["range_box"]
            lines.append(f"\n■ جعبه رنج اخیر: [{fmt_price(rb['lo'])} .. {fmt_price(rb['hi'])}]")

        if res["weekly_context"]:
            lines.append(f"■ بافت هفتگی: {res['weekly_context']}")

        lines.append("\n💡 کلیک روی جدول/دسته/نمودار = هایلایت + کانال کپی موازی")
        lines.append("💡 کلیک راست / Esc = بازگشت به نمای تمیز | چرخ ماوس = زوم")
        self.summary_text.insert(tk.END, "\n".join(lines))


if __name__ == "__main__":
    app = ChartEyeApp()
    app.mainloop()
