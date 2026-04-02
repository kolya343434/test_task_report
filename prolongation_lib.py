from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

RU_MONTH_TO_NUM: Dict[str, int] = {
    "январь": 1,
    "февраль": 2,
    "март": 3,
    "апрель": 4,
    "май": 5,
    "июнь": 6,
    "июль": 7,
    "август": 8,
    "сентябрь": 9,
    "октябрь": 10,
    "ноябрь": 11,
    "декабрь": 12,
}

EN_MONTH_TO_NUM: Dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}


def normalize_fio(value: object) -> str | None:
    """Normalize a person name (FIO): trim, collapse whitespace, keep None for empty."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip()
    if not s:
        return None
    return re.sub(r"\s+", " ", s)


def parse_ru_month_year(value: object) -> pd.Period | None:
    """Backward-compatible wrapper; supports RU/EN month formats."""
    return parse_month_year(value)


def parse_month_year(value: object) -> pd.Period | None:
    """Parse month in common headers to Period('YYYY-MM', 'M').

    Supports:
      - 'ноябрь 2022' / 'Ноябрь 2022'
      - 'Jan 2023' / 'January 2023'
      - '2023-01' / '2023/01'
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, pd.Period):
        return value.asfreq("M")

    s = str(value).strip()
    if not s:
        return None

    s_norm = re.sub(r"\s+", " ", s).lower()

    # YYYY-MM / YYYY/MM
    m = re.match(r"^(\d{4})[-/](\d{1,2})$", s_norm)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12:
            return pd.Period(year=year, month=month, freq="M")
        return None

    # MonthName YYYY (RU/EN)
    m = re.match(r"^([a-zа-яё]+)\s+(\d{4})$", s_norm)
    if m:
        month_name, year_str = m.group(1), m.group(2)
        month_num = RU_MONTH_TO_NUM.get(month_name) or EN_MONTH_TO_NUM.get(month_name)
        if not month_num:
            return None
        return pd.Period(year=int(year_str), month=int(month_num), freq="M")

    # Jan-2023, Jan_2023, etc.
    tokens = re.split(r"[^a-zа-яё0-9]+", s_norm)
    tokens = [t for t in tokens if t]
    if len(tokens) == 2 and re.fullmatch(r"\d{4}", tokens[1]):
        month_name, year_str = tokens[0], tokens[1]
        month_num = RU_MONTH_TO_NUM.get(month_name) or EN_MONTH_TO_NUM.get(month_name)
        if month_num:
            return pd.Period(year=int(year_str), month=int(month_num), freq="M")

    return None


def is_missing_am(am: str | None) -> bool:
    """Treat explicit placeholders like 'без А/М' as missing."""
    if am is None:
        return True
    s = am.strip().lower()
    return s in {"", "без а/м", "без а\\м", "без ам", "без a/m"}


def to_number_series(s: pd.Series) -> pd.Series:
    """Convert numeric-like strings to float; keep NaN for invalid."""
    # Handles '1 234,56' and other Excel-like patterns.
    s2 = s.astype(str)
    s2 = s2.str.replace("\u00A0", " ", regex=False)
    s2 = s2.str.replace(" ", "", regex=False)
    s2 = s2.str.replace(",", ".", regex=False)
    return pd.to_numeric(s2, errors="coerce")


@dataclass(frozen=True)
class PreparedData:
    events: pd.DataFrame
    """Events of project completion: columns ['id','end_month','AM'] with AM resolved."""

    shipments_long: pd.DataFrame
    """Shipments long: columns ['id','month','shipment'] where month is Period('M')."""

    financial_agg: pd.DataFrame
    """Aggregated financial per id: columns ['id', <month cols...>, 'Account']."""

    dq_conflict_am: pd.DataFrame
    """Conflicts of AM in prolongations: ['id','end_month','am_cnt']."""

    dq_financial_dups: pd.DataFrame
    """Duplicate ids in financial raw: ['id','rows_in_financial'] (only >1)."""


def prepare_prolongations(prol_raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare completion events and detect AM conflicts."""
    prol = prol_raw.copy()
    prol.columns = [c.strip() for c in prol.columns]

    required = {"id", "month", "AM"}
    missing = required - set(prol.columns)
    if missing:
        raise ValueError(f"prolongations.csv missing columns: {sorted(missing)}")

    prol["AM"] = prol["AM"].map(normalize_fio)
    prol["end_month"] = prol["month"].map(parse_ru_month_year)

    # Remove exact duplicates.
    prol = prol.drop_duplicates(subset=["id", "end_month", "AM"], keep="first")

    # Detect conflicts: same (id, end_month) -> multiple AM.
    conflict = (
        prol.groupby(["id", "end_month"])["AM"]
        .nunique(dropna=True)
        .reset_index(name="am_cnt")
    )
    conflict = conflict[conflict["am_cnt"] > 1]

    def choose_mode_am(s: pd.Series) -> str | None:
        """Choose most frequent AM; ties -> lexicographically."""
        vc = s.dropna().value_counts()
        if vc.empty:
            return None
        max_cnt = vc.max()
        return sorted(vc[vc == max_cnt].index)[0]

    events = (
        prol.sort_values(["id", "end_month"])
        .groupby(["id", "end_month"], as_index=False)
        .agg(AM=("AM", choose_mode_am))
    )
    return events, conflict


def prepare_financial(
    fin_raw: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, pd.Period]]:
    """Aggregate financial duplicates and return (fin_agg, shipments_long, dups, month_periods)."""
    fin = fin_raw.copy()
    fin.columns = [c.strip() for c in fin.columns]

    if "id" not in fin.columns:
        raise ValueError("financial_data.csv missing column: id")
    if "Account" not in fin.columns:
        raise ValueError("financial_data.csv missing column: Account")

    month_cols: list[str] = []
    month_periods: Dict[str, pd.Period] = {}
    for c in fin.columns:
        if c in {"id", "Account", "Причина дубля"}:
            continue
        p = parse_ru_month_year(c)
        if p is not None:
            month_cols.append(c)
            month_periods[c] = p
    if not month_cols:
        raise ValueError("No month columns detected in financial_data.csv")

    for c in month_cols:
        fin[c] = to_number_series(fin[c])
    fin["Account"] = fin["Account"].map(normalize_fio)

    # Aggregate: sum shipments by id.
    agg_sum = fin.groupby("id", as_index=False)[month_cols].sum(min_count=1)

    # Account: mode value.
    acc_mode = (
        fin.groupby("id")["Account"]
        .agg(lambda s: s.dropna().value_counts().index[0] if len(s.dropna()) else None)
        .reset_index()
    )
    fin_agg = agg_sum.merge(acc_mode, on="id", how="left")

    shipments_long = fin_agg.melt(
        id_vars=["id"],
        value_vars=month_cols,
        var_name="month_col",
        value_name="shipment",
    )
    shipments_long["month"] = shipments_long["month_col"].map(month_periods)
    shipments_long = shipments_long.drop(columns=["month_col"])
    shipments_long["shipment"] = shipments_long["shipment"].fillna(0.0)

    dups = fin_raw.groupby("id").size().reset_index(name="rows_in_financial")
    dups = dups[dups["rows_in_financial"] > 1].sort_values(
        "rows_in_financial", ascending=False
    )

    return fin_agg, shipments_long, dups, month_periods


def resolve_am_primary_fallback(
    events: pd.DataFrame, fin_agg: pd.DataFrame
) -> pd.DataFrame:
    """Use AM from events as primary; fallback to Account when AM is missing."""
    out = events.merge(fin_agg[["id", "Account"]], on="id", how="left")
    out["AM_primary"] = out["AM"].map(normalize_fio)
    out["AM_fallback"] = out["Account"].map(normalize_fio)
    out["AM"] = np.where(
        out["AM_primary"].map(is_missing_am), out["AM_fallback"], out["AM_primary"]
    )
    out["AM"] = pd.Series(out["AM"]).map(normalize_fio)
    out["AM"] = out["AM"].fillna("без А/М")
    return out[["id", "end_month", "AM"]].copy()


def prepare_all(
    prol_raw: pd.DataFrame, fin_raw: pd.DataFrame
) -> PreparedData:
    events, conflict_am = prepare_prolongations(prol_raw)
    fin_agg, shipments_long, dups, _month_periods = prepare_financial(fin_raw)
    events = resolve_am_primary_fallback(events, fin_agg)
    return PreparedData(
        events=events,
        shipments_long=shipments_long,
        financial_agg=fin_agg,
        dq_conflict_am=conflict_am,
        dq_financial_dups=dups,
    )


def attach_event_shipments(
    events: pd.DataFrame, shipments_long: pd.DataFrame
) -> pd.DataFrame:
    """Attach ship_m0/ship_m1/ship_m2 to each completion event."""
    evt = events.copy()
    evt["m0"] = evt["end_month"]
    evt["m1"] = evt["m0"] + 1
    evt["m2"] = evt["m0"] + 2

    ship = shipments_long.copy()

    def _merge(month_col: str, out_col: str) -> pd.DataFrame:
        return evt.merge(
            ship.rename(columns={"month": month_col, "shipment": out_col}),
            on=["id", month_col],
            how="left",
        )

    evt = _merge("m0", "ship_m0")
    evt = _merge("m1", "ship_m1")
    evt = _merge("m2", "ship_m2")
    evt[["ship_m0", "ship_m1", "ship_m2"]] = evt[
        ["ship_m0", "ship_m1", "ship_m2"]
    ].fillna(0.0)
    return evt


def add_department_total(df: pd.DataFrame, am_col: str = "AM") -> pd.DataFrame:
    dept = df.copy()
    dept[am_col] = "ВСЕ"
    return pd.concat([df, dept], ignore_index=True)


def compute_k1_k2(
    evt_ship: pd.DataFrame, months: Iterable[pd.Period]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute monthly K1/K2 and yearly aggregated coefficients for provided months."""
    months = list(months)
    evt_all = add_department_total(evt_ship)

    # K1: current month is m1
    k1_base = evt_all[evt_all["m1"].isin(months)].copy()
    k1_base["current_month"] = k1_base["m1"]
    k1_monthly = (
        k1_base.groupby(["AM", "current_month"], as_index=False)
        .agg(
            k1_den=("ship_m0", "sum"),
            k1_num=("ship_m1", lambda s: float(s[s > 0].sum())),
            ended_prev_cnt=("id", "count"),
            prolonged_prev_cnt=("ship_m1", lambda s: int((s > 0).sum())),
        )
        .assign(K1=lambda d: np.where(d["k1_den"] > 0, d["k1_num"] / d["k1_den"], np.nan))
    )

    # K2: current month is m2, only events where ship_m1 == 0
    k2_base = evt_all[evt_all["m2"].isin(months)].copy()
    k2_base = k2_base[k2_base["ship_m1"] <= 0].copy()
    k2_base["current_month"] = k2_base["m2"]
    k2_monthly = (
        k2_base.groupby(["AM", "current_month"], as_index=False)
        .agg(
            k2_den=("ship_m0", "sum"),
            k2_num=("ship_m2", lambda s: float(s[s > 0].sum())),
            ended_2mo_cnt=("id", "count"),
            prolonged_2mo_cnt=("ship_m2", lambda s: int((s > 0).sum())),
        )
        .assign(K2=lambda d: np.where(d["k2_den"] > 0, d["k2_num"] / d["k2_den"], np.nan))
    )

    k1_year = k1_monthly.groupby("AM", as_index=False).agg(
        k1_den=("k1_den", "sum"), k1_num=("k1_num", "sum")
    )
    k1_year["K1_year"] = np.where(
        k1_year["k1_den"] > 0, k1_year["k1_num"] / k1_year["k1_den"], np.nan
    )

    k2_year = k2_monthly.groupby("AM", as_index=False).agg(
        k2_den=("k2_den", "sum"), k2_num=("k2_num", "sum")
    )
    k2_year["K2_year"] = np.where(
        k2_year["k2_den"] > 0, k2_year["k2_num"] / k2_year["k2_den"], np.nan
    )

    yearly = k1_year.merge(k2_year, on="AM", how="outer")
    return k1_monthly, k2_monthly, yearly


def month_label_ru(p: pd.Period) -> str:
    ru = {
        1: "Янв",
        2: "Фев",
        3: "Мар",
        4: "Апр",
        5: "Май",
        6: "Июн",
        7: "Июл",
        8: "Авг",
        9: "Сен",
        10: "Окт",
        11: "Ноя",
        12: "Дек",
    }
    return f"{ru[int(p.month)]} {p.year}"


def export_excel_report(
    path: Path,
    months: Iterable[pd.Period],
    k1_monthly: pd.DataFrame,
    k2_monthly: pd.DataFrame,
    yearly: pd.DataFrame,
    dq_conflict_am: pd.DataFrame,
    dq_financial_dups: pd.DataFrame,
) -> None:
    """Create an Excel report with summary, per-AM detail blocks and data quality sheet."""
    import xlsxwriter  # lazy import for environments without it

    months = list(months)
    month_cols_ru = [month_label_ru(m) for m in months]

    k1_tbl = k1_monthly.copy()
    k1_tbl["month"] = k1_tbl["current_month"].map(month_label_ru)
    k1_wide = k1_tbl.pivot(index="AM", columns="month", values="K1").reindex(
        columns=month_cols_ru
    )

    k2_tbl = k2_monthly.copy()
    k2_tbl["month"] = k2_tbl["current_month"].map(month_label_ru)
    k2_wide = k2_tbl.pivot(index="AM", columns="month", values="K2").reindex(
        columns=month_cols_ru
    )

    yearly_tbl = yearly.set_index("AM")[["K1_year", "K2_year"]].copy()
    yearly_tbl = yearly_tbl.reindex(
        sorted(yearly_tbl.index, key=lambda x: (x != "ВСЕ", x))
    )

    rating = yearly_tbl.reset_index().copy()
    rating = rating[rating["AM"] != "ВСЕ"].copy()
    rating = rating.sort_values(["K1_year", "K2_year"], ascending=False)
    rating.insert(0, "Рейтинг", range(1, len(rating) + 1))

    # Year metrics
    k1_meta_year = k1_monthly.groupby("AM", as_index=False).agg(
        ended_prev_cnt=("ended_prev_cnt", "sum"),
        prolonged_prev_cnt=("prolonged_prev_cnt", "sum"),
        k1_den=("k1_den", "sum"),
        k1_num=("k1_num", "sum"),
    )
    k2_meta_year = k2_monthly.groupby("AM", as_index=False).agg(
        ended_2mo_cnt=("ended_2mo_cnt", "sum"),
        prolonged_2mo_cnt=("prolonged_2mo_cnt", "sum"),
        k2_den=("k2_den", "sum"),
        k2_num=("k2_num", "sum"),
    )
    metrics_year = (
        k1_meta_year.merge(k2_meta_year, on="AM", how="outer")
        .merge(yearly_tbl.reset_index(), on="AM", how="left")
        .set_index("AM")
    )
    metrics_year = metrics_year.reindex(
        sorted(metrics_year.index, key=lambda x: (x != "ВСЕ", x))
    )

    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        wb: xlsxwriter.Workbook = writer.book
        fmt_title = wb.add_format({"bold": True, "font_size": 14})
        fmt_header = wb.add_format({"bold": True, "bg_color": "#E6F2FF", "border": 1})
        fmt_int = wb.add_format({"num_format": "0", "border": 1})
        fmt_money = wb.add_format({"num_format": "#,##0.00", "border": 1})
        fmt_pct = wb.add_format({"num_format": "0.00%", "border": 1})

        # Сводка
        ws = wb.add_worksheet("Сводка")
        writer.sheets["Сводка"] = ws
        ws.write(0, 0, "Сводка пролонгации (2023)", fmt_title)

        start_row = 2
        ws.write(start_row, 0, "K1 (пролонгация в 1-й месяц)", fmt_header)
        k1_out = k1_wide.copy()
        k1_out.insert(0, "AM", k1_out.index)
        k1_out.to_excel(
            writer, sheet_name="Сводка", startrow=start_row + 1, startcol=0, index=False
        )
        ws.set_column(0, 0, 34)
        ws.set_column(1, 1 + len(month_cols_ru), 11, fmt_pct)
        # Светофор по значениям K1
        k1_first_data_row = start_row + 2
        k1_last_data_row = start_row + 1 + len(k1_out)
        k1_first_data_col = 1
        k1_last_data_col = len(k1_out.columns) - 1
        ws.conditional_format(
            k1_first_data_row,
            k1_first_data_col,
            k1_last_data_row,
            k1_last_data_col,
            {"type": "3_color_scale"},
        )

        start_row_2 = start_row + 3 + len(k1_out)
        ws.write(
            start_row_2,
            0,
            "K2 (пролонгация во 2-й месяц при нулевой отгрузке в 1-й)",
            fmt_header,
        )
        k2_out = k2_wide.copy()
        k2_out.insert(0, "AM", k2_out.index)
        k2_out.to_excel(
            writer,
            sheet_name="Сводка",
            startrow=start_row_2 + 1,
            startcol=0,
            index=False,
        )
        # Светофор по значениям K2
        k2_first_data_row = start_row_2 + 2
        k2_last_data_row = start_row_2 + 1 + len(k2_out)
        k2_first_data_col = 1
        k2_last_data_col = len(k2_out.columns) - 1
        ws.conditional_format(
            k2_first_data_row,
            k2_first_data_col,
            k2_last_data_row,
            k2_last_data_col,
            {"type": "3_color_scale"},
        )

        start_row_3 = start_row_2 + 3 + len(k2_out)
        ws.write(start_row_3, 0, "Годовые показатели", fmt_header)
        yearly_tbl.reset_index().rename(columns={"AM": "Аккаунт-менеджер"}).to_excel(
            writer, sheet_name="Сводка", startrow=start_row_3 + 1, startcol=0, index=False
        )
        ws.set_column(1, 2, 14, fmt_pct)

        ws.write(start_row_3, 4, "Рейтинг (по K1, затем K2)", fmt_header)
        rating.to_excel(
            writer, sheet_name="Сводка", startrow=start_row_3 + 1, startcol=4, index=False
        )
        ws.set_column(4, 4, 9, fmt_int)
        ws.set_column(5, 5, 34)
        ws.set_column(6, 7, 14, fmt_pct)
        ws.freeze_panes(2, 1)

        # Детализация
        ws2 = wb.add_worksheet("Детализация по менеджерам")
        writer.sheets["Детализация по менеджерам"] = ws2
        ws2.write(0, 0, "Детализация по менеджерам (2023)", fmt_title)

        det = pd.DataFrame({"month": months})
        det["Месяц"] = det["month"].map(month_label_ru)

        am_order = sorted(
            set(k1_monthly["AM"].unique()).union(set(k2_monthly["AM"].unique())),
            key=lambda x: (x != "ВСЕ", x),
        )
        row = 2
        for am in am_order:
            ws2.write(row, 0, am, fmt_header)

            k1_am = k1_monthly[k1_monthly["AM"] == am][
                ["current_month", "K1", "k1_den", "k1_num", "ended_prev_cnt", "prolonged_prev_cnt"]
            ].rename(columns={"current_month": "month"})
            k2_am = k2_monthly[k2_monthly["AM"] == am][
                ["current_month", "K2", "k2_den", "k2_num", "ended_2mo_cnt", "prolonged_2mo_cnt"]
            ].rename(columns={"current_month": "month"})

            block = det.merge(k1_am, on="month", how="left").merge(k2_am, on="month", how="left")
            block = block.drop(columns=["month"])
            block_out = block[
                [
                    "Месяц",
                    "K1",
                    "K2",
                    "ended_prev_cnt",
                    "prolonged_prev_cnt",
                    "k1_den",
                    "k1_num",
                    "ended_2mo_cnt",
                    "prolonged_2mo_cnt",
                    "k2_den",
                    "k2_num",
                ]
            ]
            block_out.to_excel(
                writer,
                sheet_name="Детализация по менеджерам",
                startrow=row + 1,
                startcol=0,
                index=False,
            )

            ws2.set_column(0, 0, 10)
            ws2.set_column(1, 2, 10, fmt_pct)
            ws2.set_column(3, 4, 12, fmt_int)
            ws2.set_column(5, 6, 14, fmt_money)
            ws2.set_column(7, 8, 12, fmt_int)
            ws2.set_column(9, 10, 14, fmt_money)

            chart = wb.add_chart({"type": "line"})
            n = len(block_out)
            cat = ["Детализация по менеджерам", row + 2, 0, row + 1 + n, 0]
            chart.add_series(
                {"name": "K1", "categories": cat, "values": ["Детализация по менеджерам", row + 2, 1, row + 1 + n, 1]}
            )
            chart.add_series(
                {"name": "K2", "categories": cat, "values": ["Детализация по менеджерам", row + 2, 2, row + 1 + n, 2]}
            )
            chart.set_title({"name": f"Динамика K1/K2 — {am}"})
            chart.set_y_axis({"num_format": "0%", "min": 0, "max": 1})
            chart.set_legend({"position": "bottom"})
            ws2.insert_chart(row + 1, 12, chart, {"x_scale": 1.25, "y_scale": 1.1})

            row += n + 5

        # Ключевые метрики
        ws3 = wb.add_worksheet("Ключевые метрики")
        writer.sheets["Ключевые метрики"] = ws3
        ws3.write(0, 0, "Ключевые метрики (2023)", fmt_title)
        metrics_out = metrics_year.reset_index().rename(
            columns={
                "AM": "Аккаунт-менеджер",
                "ended_prev_cnt": "Завершений (t-1) — кол-во",
                "prolonged_prev_cnt": "Пролонгаций K1 — кол-во",
                "k1_den": "Завершения (t-1) — отгрузка",
                "k1_num": "Отгрузка пролонгаций K1",
                "ended_2mo_cnt": "Завершений (t-2) без отгрузки (t-1) — кол-во",
                "prolonged_2mo_cnt": "Пролонгаций K2 — кол-во",
                "k2_den": "Завершения (t-2) без отгрузки (t-1) — отгрузка",
                "k2_num": "Отгрузка пролонгаций K2",
                "K1_year": "K1 за год",
                "K2_year": "K2 за год",
            }
        )
        metrics_out.to_excel(
            writer, sheet_name="Ключевые метрики", startrow=2, startcol=0, index=False
        )
        ws3.set_column(0, 0, 34)
        ws3.set_column(1, 2, 18, fmt_int)
        ws3.set_column(3, 4, 18, fmt_money)
        ws3.set_column(5, 6, 36, fmt_int)
        ws3.set_column(7, 8, 24, fmt_money)
        ws3.set_column(9, 10, 12, fmt_pct)
        ws3.freeze_panes(3, 1)

        # Качество данных
        ws4 = wb.add_worksheet("Качество данных")
        writer.sheets["Качество данных"] = ws4
        ws4.write(0, 0, "Контроль качества данных", fmt_title)
        ws4.write(2, 0, "Конфликты AM в prolongations (один id+месяц -> несколько AM)", fmt_header)
        if len(dq_conflict_am) == 0:
            ws4.write(3, 0, "Конфликтов не обнаружено")
            next_row = 5
        else:
            out = dq_conflict_am.copy()
            out["end_month"] = out["end_month"].astype(str)
            out.to_excel(writer, sheet_name="Качество данных", startrow=3, startcol=0, index=False)
            next_row = 5 + len(out)

        ws4.write(next_row, 0, "Дубли строк в financial_data (id встречается > 1 раза)", fmt_header)
        dq_financial_dups.head(50).to_excel(
            writer, sheet_name="Качество данных", startrow=next_row + 1, startcol=0, index=False
        )
        ws4.set_column(0, 0, 14)
        ws4.set_column(1, 1, 22, fmt_int)
