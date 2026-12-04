import pandas as pd

from ivp.data import universe as U


def _inputs():
    value = pd.Series({"A": 50.0, "B": 40.0, "C": 30.0, "D": 20.0, "E": 10.0})
    first = pd.Series({"A": pd.Timestamp("2016-01-04"), "C": pd.Timestamp("2018-03-01"),
                       "D": pd.Timestamp("2016-01-04"), "E": pd.Timestamp("2016-01-05")})
    return value, first


def test_universe_walks_down_the_ranking_and_reports_skipped_names():
    chosen, report = U.select_universe(*_inputs(), n=3, start="2016-01-31")
    assert chosen == ["A", "D", "E"]
    assert report.set_index("symbol")["reason"].to_dict() == {"B": "no minute data",
                                                              "C": "minute data starts 2018-03"}
    assert report["rank"].tolist() == [2, 3]


def test_universe_with_too_few_eligible_names_returns_all_and_says_so():
    chosen, report = U.select_universe(*_inputs(), n=10, start="2016-01-31")
    assert chosen == ["A", "D", "E"]
    assert "only 3 of 10" in report.attrs["note"]


def test_universe_can_take_every_eligible_name_in_a_rank_window():
    # ranks 2 to 4 (B, C, D): B has no bars, C starts too late, so only D qualifies
    chosen, report = U.select_universe(*_inputs(), n=None, start="2016-01-31", rank_from=2, rank_to=4)
    assert chosen == ["D"]
    assert report["symbol"].tolist() == ["B", "C"] and report.attrs["note"] == ""
