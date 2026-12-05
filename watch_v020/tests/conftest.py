import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from watch2 import models as M  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
W, WD = "Q的Apple Watch", "<<HKDevice>, name:Apple Watch, model:Watch>"
PH, PHD = "Q的iPhone", "<<HKDevice>, name:iPhone, model:iPhone>"


def dt(y, mo, d, h=0, mi=0, s=0):
    return datetime(y, mo, d, h, mi, s, tzinfo=TZ)


def smp(start, end, kind, value, src=W, dev=WD):
    return M.Sample(start, end, kind, value, src, dev, "")


def night(day_dt_onset, hours, src=W, dev=WD, stage="core"):
    return [smp(day_dt_onset, day_dt_onset + timedelta(hours=hours), M.SLEEP, stage, src, dev)]


@pytest.fixture
def tz():
    return TZ
