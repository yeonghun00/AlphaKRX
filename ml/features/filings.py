"""Build point-in-time financial observations from dated DART archive events."""
import logging

import numpy as np
import pandas as pd

from etl.financial_etl import get_available_date

AVAILABILITY = ("strict", "deadline")


def filing_events(conn, end, availability="strict"):
    """strict: usable after the archive was downloaded and the filing deadline passed.
    deadline: an archive downloaded years later still counts from the filing deadline; only the
    first archive of each period does, so later corrections keep their own dates. Restatements
    already folded into that first archive leak (standard deadline-lag practice)."""
    if availability not in AVAILABILITY:
        raise ValueError(f"filing availability must be one of {AVAILABILITY}")
    fields = ["stock_code", "available_date", "sector", "net_income", "operating_cf",
              "roe", "gpa", "earnings_growth_yoy", "fiscal_date", "assets", "equity"]
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='financial_vintages'").fetchone():
        logging.getLogger(__name__).warning("No dated filing vintages; using price data with unknown financials and sectors")
        return pd.DataFrame(columns=fields)
    events = pd.read_sql_query("SELECT * FROM financial_vintages", conn)
    if availability == "deadline" and not events.empty:
        first = events.source_stamp.eq(
            events.groupby(["stock_code", "fiscal_date", "item"]).source_stamp.transform("min"))
        events.loc[first, "available_date"] = [
            get_available_date(f, m) for f, m in zip(events.fiscal_date[first], events.fiscal_month[first])]
    events = events[events.available_date <= end].sort_values(
        ["stock_code", "available_date", "fiscal_date", "source_stamp", "item"], kind="stable")
    records = []
    for stock, history in events.groupby("stock_code", sort=False):
        periods = {}
        for available, updates in history.groupby("available_date", sort=False):
            for row in updates.itertuples():
                facts = periods.setdefault(row.fiscal_date, {})
                facts[row.item] = row
            fiscal = max(periods)
            facts = periods[fiscal]
            if (pd.Timestamp(available) - pd.Timestamp(fiscal)).days > 270:
                # A stale archive cannot supply a newly current financial statement.
                continue
            # A revision to an older period cannot refresh the age of the latest filing.
            if not updates.fiscal_date.eq(fiscal).any():
                continue
            newest = max(facts.values(), key=lambda r: r.source_stamp)
            months = (int(fiscal[5:7]) - newest.fiscal_month) % 12 or 12
            annualize = 12 / months
            def amount(key):
                return facts[key].amount if key in facts and pd.notna(facts[key].amount) else np.nan
            income, cash = amount("net_income") * annualize, amount("operating_cf") * annualize
            equity, assets = amount("equity"), amount("assets")
            growth = np.nan
            ni = facts.get("net_income")
            if ni is not None and pd.notna(ni.prior_quarter) and abs(ni.prior_quarter) > 1e7:
                growth = np.clip((ni.current_quarter - ni.prior_quarter) / abs(ni.prior_quarter), -3, 3)
            records.append((stock, available, newest.sector, income, cash,
                            income / equity if equity > 0 else np.nan,
                            amount("gross_profit") * annualize / assets if assets > 0 else np.nan,
                            growth, fiscal, assets, equity))
    return pd.DataFrame(records, columns=fields)
