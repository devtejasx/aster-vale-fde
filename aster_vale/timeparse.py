"""Deterministic date/time resolution for callbacks and consultations.

Implements Label Rules F1, F4, F5, F6, F10, F11 and F12. The LLM never computes
calendar dates; it only copies *what was said* into a structured "time spec":

    {"day_kind": "tomorrow", "n": null, "weekday": null, "day_of_month": null,
     "month": null, "year": null, "hour": 4, "minute": null, "period": null}

and this module resolves the spec against call_started_at (Asia/Kolkata).
"""
from __future__ import annotations

import calendar
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Optional

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_TIME = time(11, 0)  # F5: agreed calendar day with no time = 11:00

WEEKDAYS = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1, "tues": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

# F5 part-of-day defaults when no clock hour is given.
PERIOD_DEFAULT_HOUR = {
    "morning": 10,
    "afternoon": 15,
    "evening": 18,
    "lunch": 13,
    "noon": 12,
    # "night" is not defined by the policy; 20:00 is a documented assumption.
    "night": 20,
}

DAY_KINDS = {
    "none", "today", "tomorrow", "day_after_tomorrow", "in_n_days", "in_n_weeks",
    "in_n_hours", "in_n_minutes", "weekday", "this_weekday", "next_weekday",
    "next_week", "this_week", "date", "in_n_months", "next_month", "vague",
}


def parse_call_start(value: str) -> datetime:
    """Parse call_started_at and normalise to Asia/Kolkata (F1)."""
    dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def fmt(dt: Optional[datetime]) -> Optional[str]:
    """ISO 8601 with seconds and +05:30 exactly, or None."""
    if dt is None:
        return None
    return dt.astimezone(IST).replace(microsecond=0).isoformat(timespec="seconds")


def _int(v: Any) -> Optional[int]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, str):
        s = v.strip().lower()
        words = {
            "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
            "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
            "twenty": 20, "thirty": 30, "a": 1, "an": 1, "half": None,
        }
        if s in words:
            return words[s]
        digits = "".join(ch for ch in s if ch.isdigit())
        return int(digits) if digits else None
    return None


def _norm_period(p: Any) -> Optional[str]:
    if not p or not isinstance(p, str):
        return None
    p = p.strip().lower().replace(".", "")
    aliases = {
        "a m": "am", "am": "am", "pm": "pm", "p m": "pm",
        "morning": "morning", "afternoon": "afternoon", "evening": "evening",
        "night": "night", "lunch": "lunch", "lunchtime": "lunch", "noon": "noon",
        "midday": "noon",
    }
    return aliases.get(p)


def resolve_clock(hour: Any, minute: Any, period: Any) -> Optional[time]:
    """F5: clock-time defaults. Returns None when nothing time-like was said."""
    h = _int(hour)
    m = _int(minute) or 0
    per = _norm_period(period)
    if h is None:
        if per in PERIOD_DEFAULT_HOUR:
            return time(PERIOD_DEFAULT_HOUR[per], 0)
        return None
    if not (0 <= h <= 23) or not (0 <= m <= 59):
        return None
    if per in ("am", "morning"):
        if h == 12:
            h = 0 if per == "am" else 12
    elif per in ("pm", "afternoon", "evening", "night"):
        if h < 12:
            h += 12
    elif per in ("lunch", "noon"):
        if 1 <= h <= 7:
            h += 12
    else:
        # No explicit period: hours 1-7 mean PM, 8-11 mean AM, 12 means noon.
        if 1 <= h <= 7:
            h += 12
    return time(h, m)


def _add_months(d: date, n: int) -> date:
    y, mth = divmod(d.month - 1 + n, 12)
    y += d.year
    mth += 1
    last = calendar.monthrange(y, mth)[1]
    return date(y, mth, min(d.day, last))


def _first_of_next_month(d: date) -> date:
    return _add_months(d.replace(day=1), 1)


def resolve_spec(spec: Optional[dict], ref: datetime) -> Optional[datetime]:
    """Resolve one time spec against ref (call_started_at, IST).

    Returns an aware IST datetime, or None when the spec is vague/invalid/past.
    Past results are rejected, never repaired (F6, F9).
    """
    if not spec or not isinstance(spec, dict):
        return None
    kind = str(spec.get("day_kind") or "none").strip().lower()
    n = _int(spec.get("n"))
    clock = resolve_clock(spec.get("hour"), spec.get("minute"), spec.get("period"))
    today = ref.date()

    def at(d: date, t: Optional[time] = None) -> datetime:
        return datetime.combine(d, t or clock or DEFAULT_TIME, tzinfo=IST)

    result: Optional[datetime]
    if kind in ("vague", "this_week"):
        return None  # F4: "this week" alone is vague; F10/F12 event-only refs are vague
    elif kind == "none":
        if clock is None:
            return None
        cand = datetime.combine(today, clock, tzinfo=IST)
        # F5: time only refers to today if future, otherwise tomorrow.
        result = cand if cand > ref else cand + timedelta(days=1)
    elif kind == "today":
        if clock is None:
            return None  # "today" with no time is not a resolvable callback
        result = at(today)
    elif kind == "tomorrow":
        result = at(today + timedelta(days=1))
    elif kind == "day_after_tomorrow":
        result = at(today + timedelta(days=2))
    elif kind == "in_n_days":
        if n is None:
            return None
        result = at(today + timedelta(days=n))
    elif kind == "in_n_weeks":
        if n is None:
            return None
        result = at(today + timedelta(days=7 * n))
    elif kind == "in_n_hours":
        if n is None:
            return None
        result = ref + timedelta(hours=n)  # F10: seconds preserved
    elif kind == "in_n_minutes":
        if n is None:
            return None
        result = ref + timedelta(minutes=n)
    elif kind in ("weekday", "this_weekday", "next_weekday"):
        wd = WEEKDAYS.get(str(spec.get("weekday") or "").strip().lower())
        if wd is None:
            return None
        delta = (wd - today.weekday()) % 7
        if kind == "weekday":
            # Nearest strictly future occurrence.
            d = today + timedelta(days=delta or 7)
            result = at(d)
        elif kind == "this_weekday":
            # Nearest occurrence today or later with a future time.
            d = today + timedelta(days=delta)
            result = at(d)
            if result <= ref:
                result = at(d + timedelta(days=7))
        else:
            # Occurrence in the following Monday-Sunday week.
            next_monday = today + timedelta(days=7 - today.weekday())
            result = at(next_monday + timedelta(days=wd))
    elif kind == "next_week":
        next_monday = today + timedelta(days=7 - today.weekday())
        result = at(next_monday)
    elif kind == "date":
        dom = _int(spec.get("day_of_month"))
        month = _int(spec.get("month"))
        year = _int(spec.get("year"))
        if dom is None or not (1 <= dom <= 31):
            return None
        if month is not None and not (1 <= month <= 12):
            return None
        if year is not None and month is not None:
            try:
                result = at(date(year, month, dom))
            except ValueError:
                return None
            # explicit full past date -> rejected below
        elif month is not None:
            # Month/day without year -> next future occurrence.
            result = None
            for y in (today.year, today.year + 1, today.year + 2):
                try:
                    cand = at(date(y, month, dom))
                except ValueError:
                    continue
                if cand > ref:
                    result = cand
                    break
            if result is None:
                return None
        else:
            # Day number only -> next future occurrence of that day number.
            result = None
            base = today.replace(day=1)
            for i in range(0, 14):
                mdate = _add_months(base, i)
                if dom > calendar.monthrange(mdate.year, mdate.month)[1]:
                    continue
                cand = at(mdate.replace(day=dom))
                if cand > ref:
                    result = cand
                    break
            if result is None:
                return None
    elif kind == "in_n_months":
        result = at(_add_months(today, n if n is not None else 1))
    elif kind == "next_month":
        result = at(_first_of_next_month(today))
    else:
        return None

    if result is None or result <= ref:
        return None  # F6/F9: must be strictly future; never repaired
    return result


def resolve_earliest(options: Any, ref: datetime) -> Optional[datetime]:
    """F10: accepted alternatives / two-date windows use the earliest future option."""
    if isinstance(options, dict):
        options = [options]
    if not isinstance(options, list):
        return None
    resolved = [r for r in (resolve_spec(o, ref) for o in options) if r is not None]
    return min(resolved) if resolved else None


def day_offset(spec: Any, ref: datetime) -> Optional[int]:
    """Calendar-day offset of a (consultation) spec from the call date (day 1 = offset 0)."""
    if isinstance(spec, list):
        dt = resolve_earliest(spec, ref)
    else:
        dt = resolve_spec(spec, ref)
        if dt is None and isinstance(spec, dict):
            # A consultation "today" with no time, or a time already passed on a
            # booked same-day slot, is still offset 0 for lead quality purposes.
            kind = str(spec.get("day_kind") or "").lower()
            if kind == "today":
                return 0
    if dt is None:
        return None
    return (dt.date() - ref.date()).days


def fallback(ref: datetime, days: int) -> datetime:
    """F7/F8 fallbacks: call date + N calendar days at 11:00."""
    return datetime.combine(ref.date() + timedelta(days=days), DEFAULT_TIME, tzinfo=IST)
