from scripts.run_live import may_order


def test_orders_only_on_execution_date():
    assert may_order("today", True)
    assert not may_order("tomorrow", True)
    assert not may_order("future", True)
    assert not may_order("today", False)
