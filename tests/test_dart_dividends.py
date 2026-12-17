from etl.dart_dividends import parse


def _doc(rows):
    return "<html><style>td {}</style><table>" + "".join(
        "<tr>" + "".join(f"<td><span>{c}</span></td>" for c in r) + "</tr>" for r in rows) + "</table></html>"


def test_correction_takes_the_restated_form_and_old_filings_decode_as_euc_kr():
    doc = _doc([
        ["1. 정정관련 공시서류", "현금ㆍ현물배당 결정"],
        ["4. 정정사항", "정정항목", "정정전", "정정후"],
        ["6. 배당기준일", "2026-09-30", "2026-10-28"],      # correction table: ignored
        ["현금ㆍ현물배당 결정"],
        ["1. 배당구분", "분기배당"],
        ["3. 1주당 배당금(원)", "보통주식", "1,019"], ["", "종류주식", "-"],
        ["4. 시가배당률(%)", "보통주식", "0.34"],
        ["6. 배당기준일", "2026-10-28"], ["7. 배당금지급 예정일자", "-"],
        ["10. 이사회결의일(결정일)", "2026-11-10"],
        ["11. 기타", "1.1주당 배당금", "0.005HK$", "2.상기 배당기준일은", "2026-12-31"],  # notes repeat labels
    ])
    assert parse(doc.encode("cp949")) == {
        "kind": "분기배당", "dps_common": 1019.0, "dps_pref": None, "yield_common": 0.34,
        "record_date": "20261028", "pay_date": None, "board_date": "20261110"}
