import pandas as pd

from etl.krx_portal import Portal, month_ends, plan


def test_month_ends_and_plan_respect_series_start_dates():
    days = ["20140430", "20140502", "20140530", "20160630", "20160701"]
    assert month_ends(days) == ["20140430", "20140530", "20160630", "20160701"]
    jobs = plan(days)
    assert ("index_members", "1028", "20140430") not in jobs and ("index_members", "1028", "20140530") in jobs
    assert ("index_members", "2203", "20160630") in jobs and ("index_members", "2203", "20140530") not in jobs
    assert ("short_balance", "KOSPI", "20160630") in jobs and ("short_balance", "KOSPI", "20140530") not in jobs
    assert ("investor_flows", "KOSDAQ_individual", "20140502") in jobs


def test_membership_is_daily_while_it_decided_shortability():
    jobs = plan(["20210430", "20210503", "20210504", "20210531", "20231130", "20231201", "20231229"])
    members = {(k, d) for t, k, d in jobs if t == "index_members"}
    assert ("1028", "20210504") in members and ("2203", "20210503") in members
    assert ("1021", "20210504") not in members and ("1021", "20210430") in members
    assert ("1028", "20231130") in members and ("1028", "20231201") not in members


def test_empty_answer_is_retried_then_none_and_never_cached(tmp_path, monkeypatch):
    monkeypatch.setattr("etl.krx_portal.time.sleep", lambda s: None)
    answers = iter([pd.DataFrame(), pd.DataFrame({"stock_code": ["005930"]})])
    portal = Portal({"index_members": lambda key, day: next(answers)}, tmp_path, min_interval=0, retries=1)
    assert portal.get("index_members", "1028", "20210430").stock_code.tolist() == ["005930"]
    assert (tmp_path / "index_members" / "1028" / "20210430.csv.gz").exists()
    dead = Portal({"index_members": lambda key, day: pd.DataFrame()}, tmp_path, min_interval=0, retries=1)
    assert dead.get("index_members", "1028", "20210531") is None
    assert not (tmp_path / "index_members" / "1028" / "20210531.csv.gz").exists()
    # a cached day is served without calling KRX
    offline = Portal({"index_members": lambda key, day: 1 / 0}, tmp_path, min_interval=0, retries=0)
    assert offline.get("index_members", "1028", "20210430").stock_code.tolist() == ["005930"]
