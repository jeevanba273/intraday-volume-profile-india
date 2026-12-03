import io
import zipfile

import pandas as pd

from ivp.data import calendar as K
from ivp.data import nse


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    return buf.getvalue()


LEGACY = _zip("fo25FEB2016bhav.csv",
              "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,TIMESTAMP,\n"
              "FUTSTK,ACC,25-Feb-2016,0,XX,01-FEB-2016,\n"
              "FUTSTK,ACC,31-Mar-2016,0,XX,01-FEB-2016,\n"
              "OPTIDX,NIFTY,04-Feb-2016,7000,CE,01-FEB-2016,\n"
              "OPTIDX,BANKNIFTY,04-Feb-2016,15000,PE,01-FEB-2016,\n"
              "OPTSTK,ACC,25-Feb-2016,1300,CE,01-FEB-2016,\n")
UDIFF = _zip("BhavCopy_NSE_FO_0_0_0_20260105_F_0000.csv",
             "TradDt,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp\n"
             "2026-01-05,STF,ACC,2026-01-27,,\n"
             "2026-01-05,IDO,NIFTY,2026-01-06,26000,CE\n"
             "2026-01-05,IDF,NIFTY,2026-01-27,,\n")
CASH = _zip("BhavCopy_NSE_CM_0_0_0_20260105_F_0000.csv",
            "TradDt,TckrSymb,SctySrs,TtlTradgVol,TtlTrfVal\n"
            "2026-01-05,ACC,EQ,1000,2000000\n"
            "2026-01-05,ACC,BE,50,100000\n")


def test_expiry_rows_from_both_file_formats():
    a, b = nse.parse_expiries(LEGACY), nse.parse_expiries(UDIFF)
    assert sorted(a.loc[a["kind"] == "stock_future", "expiry"].dt.strftime("%Y-%m-%d")) == ["2016-02-25", "2016-03-31"]
    assert set(a.loc[a["kind"] == "index_option", "expiry"].dt.strftime("%Y-%m-%d")) == {"2016-02-04"}
    assert b.loc[b["kind"] == "stock_future", "expiry"].dt.strftime("%Y-%m-%d").tolist() == ["2026-01-27"]
    assert b.loc[b["kind"] == "index_option", "symbol"].tolist() == ["NIFTY"]


def test_cash_volume_keeps_ordinary_shares():
    d = nse.parse_cash_volume(CASH)
    assert d.to_dict("records") == [{"date": pd.Timestamp("2026-01-05"), "symbol": "ACC", "volume": 1000.0}]


def test_monthly_expiry_is_the_earliest_stock_futures_expiry_of_each_month():
    rows = pd.DataFrame({"kind": "stock_future", "symbol": "ACC",
                         "expiry": pd.to_datetime(["2016-02-25", "2016-03-31", "2016-03-31", "2019-04-24"])})
    out = K.expiries(rows)
    assert out["monthly"].strftime("%Y-%m-%d").tolist() == ["2016-02-25", "2016-03-31", "2019-04-24"]


def test_index_weekly_expiries_are_nifty_and_banknifty_option_expiries():
    rows = pd.DataFrame({"kind": "index_option", "symbol": ["NIFTY", "BANKNIFTY", "FINNIFTY"],
                         "expiry": pd.to_datetime(["2020-01-02", "2020-01-02", "2020-01-07"])})
    assert K.expiries(rows)["index_weekly"].strftime("%Y-%m-%d").tolist() == ["2020-01-02"]


def test_calendar_flags_mark_expiry_month_end_and_days_around_a_weekday_holiday():
    days = pd.to_datetime(["2020-02-26", "2020-02-27", "2020-02-28", "2020-03-02", "2020-03-04", "2020-03-05"])
    f = K.calendar_flags(days, monthly=pd.to_datetime(["2020-02-27"]), weekly=pd.to_datetime(["2020-03-05"]))
    assert f["expiry"].tolist() == [False, True, False, False, False, False]
    assert f["pre_expiry"].tolist() == [True, False, False, False, False, False]
    assert f["month_end"].tolist() == [False, False, True, False, False, False]  # 5 March is not a month-end
    assert f["pre_holiday"].tolist() == [False, False, False, True, False, False]   # 2020-03-03 closed
    assert f["post_holiday"].tolist() == [False, False, False, False, True, False]
    assert f["index_expiry"].tolist() == [False] * 5 + [True]
    assert f["weekday"].tolist() == [2, 3, 4, 0, 2, 3]


def test_regular_sessions_drop_weekend_and_evening_only_days():
    def day(d, start, end):
        t = pd.date_range(f"{d} {start}", f"{d} {end}", freq="min", inclusive="left")
        return pd.DataFrame({"date": t, "volume": 1})
    bars = pd.concat([day("2021-11-03", "09:15", "15:30"), day("2021-11-04", "18:15", "19:15"),  # Muhurat evening
                      day("2024-01-20", "09:15", "15:30"), day("2021-11-05", "09:15", "15:30")])  # a Saturday
    assert K.regular_sessions(bars).strftime("%Y-%m-%d").tolist() == ["2021-11-03", "2021-11-05"]


def test_the_last_day_is_a_month_end_only_if_the_month_is_over():
    f = K.calendar_flags(pd.to_datetime(["2026-12-02", "2026-12-03"]), monthly=pd.DatetimeIndex([]),
                         weekly=pd.DatetimeIndex([]))
    assert f["month_end"].tolist() == [False, False]
    g = K.calendar_flags(pd.to_datetime(["2026-07-30", "2026-07-31"]), monthly=pd.DatetimeIndex([]),
                         weekly=pd.DatetimeIndex([]))
    assert g["month_end"].tolist() == [False, True]


def test_urls_switch_format_at_the_2024_cutover():
    import datetime as dt
    assert nse.fo_url(dt.date(2016, 2, 1)).endswith("/DERIVATIVES/2016/FEB/fo01FEB2016bhav.csv.zip")
    assert nse.cm_url(dt.date(2026, 1, 5)).endswith("/cm/BhavCopy_NSE_CM_0_0_0_20260105_F_0000.csv.zip")


def test_file_date_reads_both_formats():
    import datetime as dt
    assert nse.file_date(LEGACY) == dt.date(2016, 2, 1) and nse.file_date(UDIFF) == dt.date(2026, 1, 5)


def test_a_missing_file_counts_as_a_holiday_only_once_the_day_is_old_enough():
    import datetime as dt
    today = dt.date(2026, 12, 3)
    assert not nse.missing_means_closed(dt.date(2026, 12, 3), today)
    assert not nse.missing_means_closed(dt.date(2026, 12, 1), today)
    assert nse.missing_means_closed(dt.date(2026, 11, 30), today)
