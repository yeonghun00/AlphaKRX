import sqlite3
import zipfile

import numpy as np
import pandas as pd
import pytest

from etl.delisting_settlements import proxy_settlements
from etl.financial_etl import FinancialDataLoader
from ml.backtest.execution import account_period, execution_window
from ml.backtest.sessions import sessions
from ml.backtest.stats import deflated_sharpe
from ml.features._pipeline import FeatureEngineer
from ml.features.filings import filing_events

CAL = sessions("20231101", "20240131")


@pytest.fixture
def tape():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE daily_prices(stock_code, date, value, opening_price, closing_price)")
    conn.execute("CREATE TABLE adj_daily_prices(stock_code, date, adj_opening_price, adj_closing_price)")
    for i, price in enumerate([100, 100, 80, 60, 50, 150]):
        for code in ("A", "B"):
            conn.execute("INSERT INTO daily_prices VALUES (?,?,?,?,?)", (code, CAL[i], 10, price, price))
            conn.execute("INSERT INTO adj_daily_prices VALUES (?,?,?,?)", (code, CAL[i], price, price))
    yield conn
    conn.close()


def _archive(path, rows):
    contents = pd.DataFrame(rows).to_csv(sep="\t", index=False).encode("cp949")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("report.txt", contents)


def _row(kind, code, amount, fiscal="2020-12-31"):
    return [f"재무상태표-{kind}재무제표", f"[{code}]", "co", "kospi", "1", "sector", 12,
            fiscal, "사업보고서", "KRW", "ifrs-full_Equity", "Equity", amount]


def test_import_keeps_only_vintages_and_falls_back_to_standalone(tmp_path):
    loader = FinancialDataLoader(str(tmp_path / "f.db"), str(tmp_path))
    loader.connect()
    loader.create_tables()
    path = tmp_path / "2020_4Q_BS_20230101090000.zip"
    _archive(path, [_row("연결", "000001", 100), _row("별도", "000001", 70), _row("별도", "000002", 50)])
    assert loader.process_file(path) == (2, 2)
    amounts = dict(loader.conn.execute("SELECT stock_code, amount FROM financial_vintages"))
    assert amounts == {"000001": 100, "000002": 50}
    tables = {r[0] for r in loader.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert tables == {"financial_vintages", "financial_archive_imports"}
    loader.close()


def test_deadline_mode_dates_first_archive_from_filing_deadline(tmp_path):
    loader = FinancialDataLoader(str(tmp_path / "f.db"), str(tmp_path))
    loader.connect()
    loader.create_tables()
    def save(stamp, available, value):
        loader.conn.execute("INSERT INTO financial_vintages VALUES (?,?,?,?,?,?,?,?,?,?)",
                            ("A", "2020-12-31", 12, "s", stamp, available, "net_income", value, None, None))
    save("20230101090000", "20230102", 10)   # first seen in a 2023 export
    save("20230601090000", "20230602", 20)   # later correction
    loader.conn.execute("INSERT INTO financial_vintages VALUES (?,?,?,?,?,?,?,?,?,?)",
                        ("A", "2020-12-31", 12, "s", "20230101090000", "20230102", "equity", 100, None, None))
    assert filing_events(loader.conn, "20221231").empty
    events = filing_events(loader.conn, "20221231", "deadline")
    assert events.available_date.tolist() == ["20210401"]
    assert events.roe.tolist() == [.1]
    # The correction still arrives on its own date, and is stale by then.
    assert filing_events(loader.conn, "20231231", "deadline").available_date.tolist() == ["20210401"]
    with pytest.raises(ValueError):
        filing_events(loader.conn, "20231231", "loose")
    loader.close()


def test_market_transfer_is_kept_but_reused_code_is_cut(tmp_path):
    db = tmp_path / "p.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE daily_prices(stock_code, date, value)")
        conn.execute("CREATE TABLE delisted_stocks(stock_code, delisting_date)")
        rows = [("T", d, 1) for d in ("20180207", "20180208", "20180209", "20200102")]
        rows += [("R", d, 1) for d in ("20180207", "20180208", "20200102")]
        rows += [("R", "20180209", 0)]  # zero-volume row on the delisting date is not a transfer
        conn.executemany("INSERT INTO daily_prices VALUES (?,?,?)", rows)
        conn.executemany("INSERT INTO delisted_stocks VALUES (?,?)", [("T", "2018-02-09"), ("R", "2018-02-09")])
    # The chunk starts long after the move, so continuity must come from the full tape.
    chunk = pd.DataFrame({"stock_code": ["T", "R"], "date": ["20200102", "20200102"]})
    fe = FeatureEngineer(str(db))
    assert fe._exclude_delisted(chunk).stock_code.tolist() == ["T"]
    fe.close()


def test_confirmed_halt_at_exit_sells_when_trading_resumes(tape):
    tape.execute("UPDATE daily_prices SET value=0 WHERE stock_code='B' AND date=?", (CAL[4],))
    marked = execution_window(tape, ["A", "B"], CAL[:5], 1, 3, "close", 0, 0)
    assert marked.loc["B", "sell_date"] == CAL[5]
    assert marked.loc["B", "executed_return"] == pytest.approx(.5)
    assert marked.loc["B", "passive_return"] == pytest.approx(.5)
    assert marked.loc["B", "_delayed_exit"] and not marked.loc["A", "_delayed_exit"]
    account = account_period(marked.reset_index(), {}, 1000, 0, "equal", 0, 0, False, False)
    assert set(account["holdings"]) == {"A"}


def test_halt_that_never_reopens_stays_unresolved(tape):
    tape.execute("UPDATE daily_prices SET value=0 WHERE stock_code='B' AND date>=?", (CAL[4],))
    assert np.isnan(execution_window(tape, ["B"], CAL[:5], 1, 3, "close", 0, 0).iloc[0].executed_return)


def test_stock_that_stops_trading_before_entry_is_cash(tape):
    tape.execute("CREATE TABLE cash_delistings(stock_code, last_trade_date, payment_date, net_cash_per_share)")
    tape.execute("INSERT INTO cash_delistings VALUES ('B', ?, ?, 100)", (CAL[0], CAL[0]))
    tape.execute("DELETE FROM daily_prices WHERE stock_code='B' AND date>?", (CAL[0],))
    marked = execution_window(tape, ["A", "B"], CAL[:5], 1, 3, "close", 0, 0)
    assert marked.loc["B", "unfilled"] and marked.loc["B", "executed_return"] == 0


def test_proxy_settlements_by_delisting_type(tape, monkeypatch):
    monkeypatch.setattr("etl.delisting_settlements.HALT_ZERO_DAYS", 30)
    tape.execute("CREATE TABLE delisted_stocks(stock_code, delisting_date, delisting_reason)")
    tape.execute("""CREATE TABLE cash_delistings(stock_code, last_trade_date, payment_date,
                    net_cash_per_share, source)""")
    tape.execute("DELETE FROM daily_prices WHERE stock_code IN ('A','B')")
    for code, dates in {"M": CAL[:1], "D": CAL[:30], "H": CAL[:1], "T": CAL[:32], "K": CAL[:1]}.items():
        tape.executemany("INSERT INTO daily_prices VALUES (?,?,?,?,?)", [(code, d, 10, 40, 40) for d in dates])
    delisted = CAL[30][:4] + "-" + CAL[30][4:6] + "-" + CAL[30][6:]
    tape.executemany("INSERT INTO delisted_stocks VALUES (?,?,?)", [
        ("M", delisted, "피흡수합병"),          # long pre-merger halt: deal price
        ("D", delisted, "감사의견 거절"),        # traded to the end (정리매매): last close
        ("H", delisted, "감사의견 거절"),        # silent month-long halt: zero
        ("T", delisted, "유가증권시장 이전상장"),  # keeps trading: not an exit
        ("K", delisted, "감사의견 거절"),        # documented elsewhere: untouched
    ])
    tape.execute("INSERT INTO cash_delistings VALUES ('K', ?, ?, 7, 'court filing')", (CAL[0], CAL[0]))
    # Absorbed in a merger after a long halt; KIND only says "dissolution": deal price, not zero.
    tape.execute("INSERT INTO daily_prices VALUES ('S', ?, 10, 40, 40)", (CAL[0],))
    tape.execute("INSERT INTO delisted_stocks VALUES ('S', ?, '해산 사유 발생')", (delisted,))
    # Preferred shares KIND never lists: alone -> last close; with a failed, halted common -> zero.
    tape.executemany("INSERT INTO daily_prices VALUES (?,?,?,?,?)",
                     [("P00005", d, 10, 30, 30) for d in CAL[:20]]
                     + [("Q00000", CAL[0], 10, 9, 9), ("Q00005", CAL[0], 10, 8, 8)])
    tape.execute("INSERT INTO delisted_stocks VALUES ('Q00000', ?, '감사의견 거절')", (delisted,))
    # Reused code: KIND has only a 2002 event, the real exit is missing -> last close.
    # Merged stock with a zero-volume row on its delisting date: an exit, not a transfer.
    tape.executemany("INSERT INTO daily_prices VALUES (?,?,?,?,?)",
                     [("R", CAL[0], 10, 5, 5), ("Z", CAL[0], 10, 6, 6), ("Z", CAL[30], 0, 6, 6)])
    tape.executemany("INSERT INTO delisted_stocks VALUES (?,?,?)",
                     [("R", "2002-04-27", "신청에 의한 상장폐지"), ("Z", delisted, "피흡수합병")])
    # Still listed, halted on the last day: long halt (> 30 days here) -> zero, short halt -> last close.
    tape.executemany("INSERT INTO daily_prices VALUES (?,?,?,?,?)",
                     [("W", d, 10 if i == 0 else 0, 7, 7) for i, d in enumerate(CAL[:32])]
                     + [("V", d, 10 if i < 28 else 0, 3, 3) for i, d in enumerate(CAL[:32])])
    rows = {r[0]: r for r in proxy_settlements(tape)}
    assert rows["W"][3] == 0 and rows["W"][1] == CAL[0] and rows["V"][3] == 3 and rows["V"][1] == CAL[27]
    assert set(rows) == {"M", "D", "H", "S", "P00005", "Q00000", "Q00005", "R", "Z", "W", "V"}
    assert rows["R"][3] == 5 and rows["Z"][3] == 6
    assert rows["M"][3] == 40 and rows["D"][3] == 40 and rows["H"][3] == 0
    assert rows["S"][3] == 40 and rows["P00005"][3] == 30 and rows["P00005"][1] == CAL[19]
    assert rows["Q00000"][3] == 0 and rows["Q00005"][3] == 0
    assert rows["D"][1] == rows["D"][2] == CAL[29]
    assert all(r[4].startswith("proxy:") for r in rows.values())


def test_deflated_sharpe_penalises_more_trials():
    r = pd.Series(np.random.default_rng(1).normal(.01, .05, 60))
    one, hurdle_one = deflated_sharpe(r, 1)
    many, hurdle_many = deflated_sharpe(r, 100)
    assert hurdle_one == 0 and hurdle_many > 0
    assert 0 < many < one < 1
    assert np.isnan(deflated_sharpe([.02] * 10)[0])
