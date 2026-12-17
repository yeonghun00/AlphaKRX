import json

import pytest
import requests

from etl import krx_api
from etl.krx_api import KRXAPI, KRXFetchError, fetch_ordered


class _Resp:
    def __init__(self, code, body):
        self.status_code, self._body, self.text = code, body, json.dumps(body)

    def json(self):
        return self._body


def _api(monkeypatch, tmp_path, get, **cfg):
    monkeypatch.setattr(krx_api.time, "sleep", lambda s: None)
    api = KRXAPI("key", {"backfill_request_delay": 0, **cfg}, cache_dir=tmp_path)
    monkeypatch.setattr(api, "_session", lambda: type("S", (), {"get": staticmethod(get)})())
    return api


def test_retries_then_serves_from_cache(monkeypatch, tmp_path):
    calls = []
    row = {"BAS_DD": "20180504", "ISU_CD": "005930", "ISU_NM": "삼성전자", "TDD_CLSPRC": "51,900"}

    def get(url, params, timeout):
        calls.append(params["basDd"])
        return _Resp(500, {}) if len(calls) == 1 else _Resp(200, {"OutBlock_1": [row]})

    api = _api(monkeypatch, tmp_path, get)
    rows = api.fetch_data_for_date_parallel("20180504", ["kospi"])["kospi"]
    assert rows[0]["TDD_CLSPRC"] == "51900" and rows[0]["market_type"] == "kospi"
    api.fetch_data_for_date_parallel("20180504", ["kospi"])
    assert len(calls) == 2  # one retry, then the second call came from the raw cache


def test_failure_raises_instead_of_looking_like_a_holiday(monkeypatch, tmp_path):
    def get(*a, **k):
        raise requests.ConnectionError("down")

    api = _api(monkeypatch, tmp_path, get, max_retries=1)
    with pytest.raises(KRXFetchError):
        api.fetch_index_data_parallel("20180504", ["kospi_index"])
    assert not list(tmp_path.rglob("*.gz"))


def test_fetch_ordered_keeps_date_order_and_reports_failures():
    def fetch(day):
        if day == "b":
            raise KRXFetchError("x")
        return day.upper()

    out = list(fetch_ordered(fetch, list("abcde"), workers=2))
    assert [d for d, _ in out] == list("abcde")
    assert isinstance(out[1][1], KRXFetchError) and out[4][1] == "E"
