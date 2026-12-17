import sqlite3

import numpy as np
import pandas as pd
import pytest

from etl.financial_etl import FinancialDataLoader
from ml.backtest.execution import account_period, execution_window
from ml.backtest.sessions import purged_training, sessions
from ml.backtest.stats import compute_core_stats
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


def test_return_uses_exact_session_even_after_eligibility_gap(tape):
    # B disappears from the tape at the scheduled exit and returns at a much higher price.
    tape.execute("DELETE FROM daily_prices WHERE stock_code='B' AND date=?", (CAL[4],))
    marked = execution_window(tape, ["A", "B"], CAL[:5], 1, 3, "close", 0, 0)
    assert marked.loc["A", "executed_return"] == -.5
    assert pd.isna(marked.loc["B", "executed_return"])
    assert marked.sell_date.eq(CAL[4]).all()
    with pytest.raises(ValueError, match="Unresolved execution"):
        account_period(marked.reset_index(), {}, 1000, 0, "equal", 0, 0, True, True)


def test_missing_entry_is_distinct_from_confirmed_suspension(tape):
    tape.execute("UPDATE daily_prices SET value=0 WHERE stock_code='A' AND date=?", (CAL[1],))
    tape.execute("DELETE FROM daily_prices WHERE stock_code='B' AND date=?", (CAL[1],))
    marked = execution_window(tape, ["A", "B"], CAL[:5], 1, 3, "open", 0, 0)
    assert marked.loc["A", "unfilled"] and marked.loc["A", "executed_return"] == 0
    assert not marked.loc["B", "unfilled"] and pd.isna(marked.loc["B", "executed_return"])


def test_stop_fills_after_breach_and_benchmark_keeps_original_window(tape):
    marked = execution_window(tape, ["A"], CAL[:5], 1, 3, "close", 0, .12)
    assert marked.iloc[0].sell_date == CAL[3]
    assert marked.iloc[0].executed_return == pytest.approx(-.40)
    assert marked.iloc[0].passive_return == -.50
    account = account_period(marked.reset_index(), {}, 1000, 0, "equal", .01, .02, True, False)
    assert account["holdings"] == {}
    # Nine shares cost 900 plus 9. Sell at 60, paying another 10.80.
    assert account["nav"] == pytest.approx(620.2)


def test_twap_requires_every_scheduled_slice(tape):
    marked = execution_window(tape, ["A"], CAL[:5], 1, 4, "close", 2, 0)
    assert marked.iloc[0].executed_return == pytest.approx((55/100 + 55/80)/2 - 1)
    tape.execute("DELETE FROM adj_daily_prices WHERE date=?", (CAL[1],))
    assert np.isnan(execution_window(tape, ["A"], CAL[:5], 1, 4, "close", 2, 0).iloc[0].executed_return)


def test_same_names_still_trade_to_rebalance_drifted_weights(tape):
    marked = execution_window(tape, ["A", "B"], CAL[:5], 1, 3, "close", 0, 0).reset_index()
    marked["executed_return"] = 0.
    result = account_period(marked, {"A": 700, "B": 300}, 1000, 0, "equal", 0, .01, False, False)
    assert result["cost"] > 0
    assert result["cash"] >= -1e-9
    assert result["nav"] + result["cost"] * 1000 == pytest.approx(1000)


def test_purge_both_boundaries_and_do_not_drop_missing_mature_outcomes():
    cal = sessions("20190101", "20220115")
    train = pd.DataFrame({"date": cal[cal < "20220101"], "target": 1., "stock_code": "A"})
    train["label_complete_date"] = train.date.map(pd.Series(cal, index=cal).shift(-5))
    sub, val = purged_training(train, "20220103", cal, 6, "target")
    assert sub.label_complete_date.max() < val.date.min()
    assert val.label_complete_date.max() < "20220103"
    train.loc[0, "target"] = np.nan
    with pytest.raises(ValueError, match="Unresolved mature"):
        purged_training(train, "20220103", cal, 6, "target")


def test_filing_correction_does_not_change_earlier_events():
    loader = FinancialDataLoader(":memory:", ".")
    loader.connect()
    loader.create_tables()
    conn = loader.conn
    def save(stamp, date, item, value):
        conn.execute("INSERT INTO financial_vintages VALUES (?,?,?,?,?,?,?,?,?,?)",
                     ("A", "2020-12-31", 12, "sector", stamp, date, item, value, None, None))
    save("20210401090000", "20210402", "equity", 100)
    save("20210401090000", "20210402", "net_income", 10)
    save("20210701110000", "20210702", "net_income", -20)
    early = filing_events(conn, "20210630")
    full = filing_events(conn, "20210801")
    pd.testing.assert_frame_equal(full.iloc[:1], early)
    assert list(full.roe) == [.1, -.2]
    loader.close()


def test_initial_drawdown_active_tests_and_periodic_sharpe():
    returns = pd.Series([-.1, .2, .05, -.02])
    results = pd.DataFrame({"year": 2023, "portfolio_return": returns, "benchmark_return": returns,
                            "alpha": 0., "period_start": "20230102", "period_end": "20240102"})
    stats = compute_core_stats(results)
    assert stats["max_dd"] == pytest.approx(-.1)
    assert stats["sharpe"] == pytest.approx(returns.mean()/returns.std()*np.sqrt(4/stats["elapsed_years"]))
    assert np.isnan(stats["sig"]["ols_tstat"])
    assert "n_sig_5pct" not in stats["sig"]


def test_known_cash_settlement_including_total_loss(tape):
    tape.execute("CREATE TABLE cash_delistings(stock_code, last_trade_date, payment_date, net_cash_per_share)")
    tape.execute("INSERT INTO cash_delistings VALUES ('A', ?, ?, 0)", (CAL[2], CAL[4]))
    tape.execute("DELETE FROM daily_prices WHERE stock_code='A' AND date>?", (CAL[2],))
    p = execution_window(tape, ["A"], CAL[:5], 1, 3, "close", 0, 0)
    assert p.iloc[0].settled and p.iloc[0].executed_return == -1
    assert p.iloc[0].sell_date == CAL[4]
    early = execution_window(tape, ["A"], CAL[:4], 1, 2, "close", 0, 0)
    assert np.isnan(early.iloc[0].executed_return)


def test_financial_archive_timestamp_applies_at_normal_import(tmp_path):
    import zipfile

    loader = FinancialDataLoader(str(tmp_path / "vintages.db"), str(tmp_path))
    loader.connect()
    loader.create_tables()
    for stamp, amount in [("20210517090000", 100000000), ("20210701160000", 250000000)]:
        path = tmp_path / f"2021_1Q_PL_{stamp}.zip"
        row = ["연결", "[000001]", "company", "kospi", "12", "sector", 12,
               "2021-03-31", "1분기보고서", "KRW", "ifrs-full_ProfitLoss", "NI",
               amount, amount, 100000000, 100000000, 100000000, 100000000]
        contents = pd.DataFrame([row]).to_csv(sep="\t", index=False).encode("cp949")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("report.txt", contents)
        loader.process_file(path)
        loader.process_file(path)
    early = filing_events(loader.conn, "20210517")
    assert early.empty
    events = filing_events(loader.conn, "20210702")
    assert events.available_date.tolist() == ["20210518", "20210702"]
    assert events.earnings_growth_yoy.tolist() == [0, 1.5]
    assert loader.conn.execute("select count(*) from financial_archive_imports").fetchone()[0] == 2
    loader.close()


def test_cli_calendar_continues_across_refits_and_stops_before_holdout(tmp_path, monkeypatch):
    """Drive the normal CLI with a deterministic feature panel and three quoted stocks."""
    import sys
    import scripts.run_backtest as runner
    from ml.features import FeatureEngineer

    dates = sessions("20190102", "20240131")
    db = tmp_path / "market.db"
    codes = ["000001", "000002", "000003"]
    panel = pd.MultiIndex.from_product([dates, codes], names=["date", "stock_code"]).to_frame(index=False)
    panel["price"] = np.repeat(100 * 1.001 ** np.arange(len(dates)), len(codes))
    with sqlite3.connect(db) as conn:
        (panel.assign(value=10000, opening_price=panel.price, closing_price=panel.price)
         .drop(columns="price").to_sql("daily_prices", conn, index=False))
        (panel.assign(adj_opening_price=panel.price, adj_closing_price=panel.price)
         .drop(columns="price").to_sql("adj_daily_prices", conn, index=False))
    def features(self, start_date, end_date, target_horizon, **kwargs):
        assert end_date == "20231231"
        f = panel[panel.date.le(end_date)].copy()
        f = f.rename(columns={"price": "closing_price"})
        f["market_cap"], f["value"], f["sector"], f["name"] = 1000000, 10000, "one", "stock"
        f["roe"] = f.stock_code.astype(int)
        f["target_rank_42d"] = f.roe / 3
        f["forward_return_42d"] = 1.001**42 - 1
        return f
    monkeypatch.setattr(FeatureEngineer, "prepare_ml_data", features)
    monkeypatch.setattr(runner, "_generate_picks_chart", lambda *a, **k: None)
    monkeypatch.setattr(runner, "summarize", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(sys, "argv", ["run_backtest.py", "--db", str(db), "--start", "20190102",
                        "--end", "20240131", "--holdout-start-year", "2024", "--horizon", "42",
                        "--benchmark", "universe_cap", "--min-market-cap", "0", "--top-n", "2",
                        "--train-years", "2", "--no-cash-out", "--buy-fee", "0", "--sell-fee", "0",
                        "--slippage-pct", "0", "--portfolio-size", "0", "--disable-turnover-test",
                        "--model-jobs", "1", "--n-estimators", "2", "--save-picks"])
    runner.main()
    out = pd.read_csv(tmp_path / "runs/run/results.csv", dtype={"period_start": str, "period_end": str})
    assert list(out.test_year.unique()) == [2021, 2022, 2023]
    assert out.period_end.iloc[-1] < "20240101"
    assert out.period_end.iloc[:-1].tolist() == out.period_start.iloc[1:].tolist()
    assert np.allclose(out.portfolio_return, 1.001**42 - 1)
    assert np.allclose(out.benchmark_return, out.portfolio_return)


def test_flat_predictions_do_not_acquire_a_ticker_or_market_size_signal():
    from ml.models.scoring import rank_scores
    panel = pd.DataFrame({"score": [1.] * 5, "market_type": ["kospi"] * 2 + ["kosdaq"] * 3})
    assert rank_scores(panel, "score", False).eq(.5).all()


def test_missing_index_session_never_uses_a_later_quote(tmp_path):
    from ml.backtest.benchmark import load_benchmark_returns
    path = tmp_path / "index.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE index_daily_prices(date, index_code, closing_index)")
        conn.executemany("INSERT INTO index_daily_prices VALUES (?, 'idx', ?)",
                         [(CAL[0], 100), (CAL[2], 105), (CAL[3], 110)])
    result = load_benchmark_returns(str(path), "idx", 1)
    assert CAL[0] not in result
    assert result[CAL[2]] == pytest.approx(110/105-1)


def test_portfolio_total_loss_is_recorded(tape):
    p = execution_window(tape, ["A"], CAL[:5], 1, 3, "close", 0, 0).reset_index()
    p["executed_return"], p["settled"] = -1., True
    loss = account_period(p, {}, 1000, 0, "equal", 0, 0, True, False)
    assert loss["net"] == -1 and loss["nav"] == 0 and not loss["holdings"]
    following = account_period(p, loss["holdings"], loss["nav"], 0, "equal", 0, 0, True, True)
    assert following["nav"] == 0 and following["net"] == 0


def test_verifier_rejects_off_schedule_sell_even_if_prices_match(monkeypatch):
    pytest.importorskip("FinanceDataReader")
    from verification import verify_backtest as verify

    quotes = pd.DataFrame({"close": 100., "open": 100.}, index=pd.to_datetime(CAL))
    monkeypatch.setattr(verify, "_fetch", lambda *args: quotes)
    column = "forward_return_3d_lag1_close"
    picks = pd.DataFrame({"date": [CAL[0], CAL[0]], "stock_code": ["A", "B"],
                          "buy_date": CAL[1], "sell_date": [CAL[4], CAL[8]], column: 0.})
    result = verify.verify_picks(picks, column, .01, request_delay=0).set_index("stock_code")
    assert result.at["A", "status"] == "match"
    assert result.at["B", "status"] == "off_schedule"


def test_calendar_skips_krx_closures_the_library_misses():
    cal = sessions("20240901", "20241031")
    assert "20241001" not in cal and "20240930" in cal and "20241002" in cal
