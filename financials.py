import pandas as pd
import os

FIN_DIR = "./fin"

ROW_YEARS         = 15
ROW_SALES         = 16
ROW_DEPRECIATION  = 25
ROW_INTEREST      = 26
ROW_PBT           = 27
ROW_NET_PROFIT    = 29
ROW_EQUITY        = 56
ROW_RESERVES      = 57
ROW_BORROWINGS    = 58
ROW_CWIP          = 62
ROW_RECEIVABLES   = 66
ROW_INVENTORY     = 67
ROW_CASH_BANK     = 68
ROW_CASH_OPS      = 81
ROW_CASH_INV      = 82
ROW_CASH_FIN      = 83
ROW_NET_CASH      = 84

# Quarterly section rows
ROW_Q_DATES      = 40
ROW_Q_SALES      = 41
ROW_Q_EXPENSES   = 42
ROW_Q_OTHER_INC  = 43
ROW_Q_DEP        = 44
ROW_Q_INTEREST   = 45
ROW_Q_PBT        = 46
ROW_Q_TAX        = 47
ROW_Q_NET_PROFIT = 48
ROW_Q_OP_PROFIT  = 49

def _safe(val):
    try:
        f = float(val)
        return round(f, 2) if not pd.isna(f) else None
    except:
        return None

def _pct(num, denom):
    try:
        return round((num / denom) * 100, 1)
    except:
        return None

def _days(val, sales):
    try:
        return round((val / sales) * 365, 0)
    except:
        return None

def load_financials(company: str, years: int = 3) -> str:
    """Returns formatted text string for LLM prompt injection."""
    data = load_financials_json(company, years)
    if "error" in data:
        return f"[{data['error']}]"

    lines = [f"FINANCIALS — {company.upper()} (Cr INR)"]
    for section in data["sections"]:
        lines.append(f"\n{section['title']}")
        lines.append("  " + "  |  ".join(["Metric".ljust(28)] + data["years"]))
        for row in section["rows"]:
            vals = "  |  ".join(str(v) + row.get("suffix","") if v is not None else "N/A" for v in row["values"])
            lines.append(f"  {row['label']:<28} {vals}")
    return "\n".join(lines)

def load_financials_json(company: str, years: int = 3) -> dict:
    """Returns structured dict for frontend rendering."""
    path = os.path.join(FIN_DIR, f"{company.upper()}.xlsx")
    if not os.path.exists(path):
        return {"error": f"No financial data found for {company}"}

    df = pd.read_excel(path, sheet_name="Data Sheet", header=None)

    year_row  = df.iloc[ROW_YEARS]
    year_cols = [
        (i, pd.to_datetime(year_row.iloc[i]).year)
        for i in range(1, len(year_row))
        if pd.notnull(year_row.iloc[i])
    ]
    year_cols   = year_cols[-years:]
    year_labels = [f"FY{y}" for _, y in year_cols]

    def get_row(row_idx):
        return [_safe(df.iloc[row_idx, col_i]) for col_i, _ in year_cols]

    sales        = get_row(ROW_SALES)
    dep          = get_row(ROW_DEPRECIATION)
    interest     = get_row(ROW_INTEREST)
    pbt          = get_row(ROW_PBT)
    net_profit   = get_row(ROW_NET_PROFIT)
    equity       = get_row(ROW_EQUITY)
    reserves     = get_row(ROW_RESERVES)
    borrowings   = get_row(ROW_BORROWINGS)
    cwip         = get_row(ROW_CWIP)
    receivables  = get_row(ROW_RECEIVABLES)
    inventory    = get_row(ROW_INVENTORY)
    cash_bank    = get_row(ROW_CASH_BANK)
    cash_ops     = get_row(ROW_CASH_OPS)
    cash_inv     = get_row(ROW_CASH_INV)
    cash_fin     = get_row(ROW_CASH_FIN)
    net_cash     = get_row(ROW_NET_CASH)

    n = len(year_labels)

    ebitda        = [_safe(pbt[i] + interest[i] + dep[i]) if all(x is not None for x in [pbt[i], interest[i], dep[i]]) else None for i in range(n)]
    ebitda_margin = [_pct(ebitda[i], sales[i]) for i in range(n)]
    net_margin    = [_pct(net_profit[i], sales[i]) for i in range(n)]
    net_worth     = [_safe(equity[i] + reserves[i]) if all(x is not None for x in [equity[i], reserves[i]]) else None for i in range(n)]
    debt_equity   = [round(borrowings[i] / net_worth[i], 2) if net_worth[i] and net_worth[i] != 0 else None for i in range(n)]
    debtor_days   = [_days(receivables[i], sales[i]) for i in range(n)]
    inv_days      = [_days(inventory[i], sales[i]) for i in range(n)]

    def r(label, values, suffix=""):
        return {"label": label, "values": values, "suffix": suffix}

    return {
        "years": year_labels,
        "sections": [
            {
                "title": "Profitability",
                "rows": [
                    r("Revenue (₹ Cr)", sales),
                    r("EBITDA (₹ Cr)", ebitda),
                    r("EBITDA Margin", ebitda_margin, "%"),
                    r("Net Profit (₹ Cr)", net_profit),
                    r("Net Margin", net_margin, "%"),
                ]
            },
            {
                "title": "Balance Sheet",
                "rows": [
                    r("Borrowings (₹ Cr)", borrowings),
                    r("Net Worth (₹ Cr)", net_worth),
                    r("Debt / Equity", debt_equity, "x"),
                    r("CWIP (₹ Cr)", cwip),
                    r("Cash & Bank (₹ Cr)", cash_bank),
                ]
            },
            {
                "title": "Working Capital",
                "rows": [
                    r("Receivables (₹ Cr)", receivables),
                    r("Inventory (₹ Cr)", inventory),
                    r("Debtor Days", debtor_days, " days"),
                    r("Inventory Days", inv_days, " days"),
                ]
            },
            {
                "title": "Cash Flow",
                "rows": [
                    r("Cash from Operations", cash_ops),
                    r("Cash from Investing", cash_inv),
                    r("Cash from Financing", cash_fin),
                    r("Net Cash Flow", net_cash),
                ]
            }
        ]
    }

def load_quarterly_financials(company: str, quarters: int = 6) -> dict:
    """
    Returns last N quarters of key financials as structured dict.
    Used for both LLM injection and frontend rendering.
    """
    path = os.path.join(FIN_DIR, f"{company.upper()}.xlsx")
    if not os.path.exists(path):
        return {"error": f"No financial data found for {company}"}

    df = pd.read_excel(path, sheet_name="Data Sheet", header=None)

    # Get quarterly date headers
    date_row  = df.iloc[ROW_Q_DATES]
    q_cols    = [
        (i, pd.to_datetime(date_row.iloc[i]))
        for i in range(1, len(date_row))
        if pd.notnull(date_row.iloc[i])
    ]
    q_cols = q_cols[-quarters:]

    def quarter_label(dt):
        month = dt.month
        year  = dt.year
        if month in [4, 5, 6]:
            return f"Q1 FY{str(year)[-2:]}"
        elif month in [7, 8, 9]:
            return f"Q2 FY{str(year)[-2:]}"
        elif month in [10, 11, 12]:
            return f"Q3 FY{str(year)[-2:]}"
        else:
            return f"Q4 FY{str(year-1)[-2:]}{str(year)[-2:]}"

    labels = [quarter_label(dt) for _, dt in q_cols]

    def get_row(row_idx):
        return [_safe(df.iloc[row_idx, col_i]) for col_i, _ in q_cols]

    sales      = get_row(ROW_Q_SALES)
    op_profit  = get_row(ROW_Q_OP_PROFIT)
    dep        = get_row(ROW_Q_DEP)
    interest   = get_row(ROW_Q_INTEREST)
    pbt        = get_row(ROW_Q_PBT)
    net_profit = get_row(ROW_Q_NET_PROFIT)

    n = len(labels)

    ebitda        = [_safe(op_profit[i] + dep[i]) if all(x is not None for x in [op_profit[i], dep[i]]) else None for i in range(n)]
    ebitda_margin = [_pct(ebitda[i], sales[i]) for i in range(n)]
    net_margin    = [_pct(net_profit[i], sales[i]) for i in range(n)]

    def r(label, values, suffix=""):
        return {"label": label, "values": values, "suffix": suffix}

    return {
        "quarters": labels,
        "rows": [
            r("Revenue (₹ Cr)", sales),
            r("EBITDA (₹ Cr)", ebitda),
            r("EBITDA Margin", ebitda_margin, "%"),
            r("Net Profit (₹ Cr)", net_profit),
            r("Net Margin", net_margin, "%"),
        ]
    }


def load_quarterly_text(company: str, quarters: int = 6) -> str:
    """Returns quarterly financials as formatted text for LLM prompt injection."""
    data = load_quarterly_financials(company, quarters)
    if "error" in data:
        return f"[{data['error']}]"

    lines = [f"QUARTERLY FINANCIALS — {company.upper()} (Cr INR, last {quarters} quarters)"]
    header = "  " + " " * 28 + "  |  ".join(data["quarters"])
    lines.append(header)
    lines.append("-" * 80)
    for row in data["rows"]:
        vals = "  |  ".join(
            f"{v}{row['suffix']}" if v is not None else "N/A"
            for v in row["values"]
        )
        lines.append(f"  {row['label']:<28} {vals}")
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    for company in ["MANORAMA", "PRIVI", "MARKS"]:
        print(json.dumps(load_financials_json(company), indent=2))
        print(load_quarterly_text(company))
        print()