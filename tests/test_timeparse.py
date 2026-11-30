import unittest

from aster_vale.timeparse import day_offset, fmt, parse_call_start, resolve_clock, resolve_earliest, resolve_spec

MON = parse_call_start("2026-11-09T14:00:00+05:30")  # EX1-EX4 reference: Monday 14:00


def R(ref, **spec):
    return fmt(resolve_spec(spec, ref))


class PolicyExamples(unittest.TestCase):
    def test_ex1_tomorrow_at_4(self):
        self.assertEqual(R(MON, day_kind="tomorrow", hour=4), "2026-11-10T16:00:00+05:30")


class ClockDefaults(unittest.TestCase):  # F5
    def test_hours_without_period(self):
        self.assertEqual(resolve_clock(1, None, None).hour, 13)
        self.assertEqual(resolve_clock(7, None, None).hour, 19)
        self.assertEqual(resolve_clock(8, None, None).hour, 8)
        self.assertEqual(resolve_clock(11, None, None).hour, 11)
        self.assertEqual(resolve_clock(12, None, None).hour, 12)

    def test_explicit_period_wins(self):
        self.assertEqual(resolve_clock(8, None, "evening").hour, 20)
        self.assertEqual(resolve_clock(5, None, "am").hour, 5)
        self.assertEqual(resolve_clock(10, 30, "morning").strftime("%H:%M"), "10:30")

    def test_part_of_day_defaults(self):
        self.assertEqual(resolve_clock(None, None, "morning").hour, 10)
        self.assertEqual(resolve_clock(None, None, "afternoon").hour, 15)
        self.assertEqual(resolve_clock(None, None, "evening").hour, 18)
        self.assertEqual(resolve_clock(None, None, "lunch").hour, 13)

    def test_day_without_time_is_11(self):
        self.assertEqual(R(MON, day_kind="day_after_tomorrow"), "2026-11-11T11:00:00+05:30")

    def test_time_only_today_if_future_else_tomorrow(self):
        self.assertEqual(R(MON, day_kind="none", hour=5), "2026-11-09T17:00:00+05:30")
        self.assertEqual(R(MON, day_kind="none", hour=11), "2026-11-10T11:00:00+05:30")


class RelativeDays(unittest.TestCase):  # F4
    def test_bare_weekday_strictly_future(self):
        self.assertEqual(R(MON, day_kind="weekday", weekday="monday"), "2026-11-16T11:00:00+05:30")
        self.assertEqual(R(MON, day_kind="weekday", weekday="wednesday"), "2026-11-11T11:00:00+05:30")

    def test_this_weekday_today_if_time_future(self):
        self.assertEqual(R(MON, day_kind="this_weekday", weekday="monday", hour=6), "2026-11-09T18:00:00+05:30")
        self.assertEqual(R(MON, day_kind="this_weekday", weekday="monday", hour=10), "2026-11-16T10:00:00+05:30")

    def test_next_weekday_is_following_week(self):
        self.assertEqual(R(MON, day_kind="next_weekday", weekday="wednesday"), "2026-11-18T11:00:00+05:30")
        sat = parse_call_start("2026-11-14T10:00:00+05:30")
        self.assertEqual(R(sat, day_kind="next_weekday", weekday="monday"), "2026-11-16T11:00:00+05:30")

    def test_next_week_is_next_monday(self):
        self.assertEqual(R(MON, day_kind="next_week"), "2026-11-16T11:00:00+05:30")

    def test_this_week_and_event_are_vague(self):
        self.assertIsNone(R(MON, day_kind="this_week"))
        self.assertIsNone(R(MON, day_kind="vague"))

    def test_in_n_days(self):
        self.assertEqual(R(MON, day_kind="in_n_days", n=2), "2026-11-11T11:00:00+05:30")


class AbsoluteAndIntervals(unittest.TestCase):  # F6, F10, F11
    def test_day_of_month_next_future_occurrence(self):
        ref = parse_call_start("2026-10-15T18:28:03+05:30")
        self.assertEqual(R(ref, day_kind="date", day_of_month=26), "2026-10-26T11:00:00+05:30")
        self.assertEqual(R(ref, day_kind="date", day_of_month=3), "2026-11-03T11:00:00+05:30")

    def test_month_day_without_year(self):
        ref = parse_call_start("2026-12-20T10:00:00+05:30")
        self.assertEqual(R(ref, day_kind="date", day_of_month=5, month=1), "2027-01-05T11:00:00+05:30")

    def test_explicit_past_full_date_rejected(self):
        self.assertIsNone(R(MON, day_kind="date", day_of_month=1, month=11, year=2026))

    def test_past_same_day_time_rejected(self):
        self.assertIsNone(R(MON, day_kind="today", hour=10, period="am"))

    def test_minutes_hours_preserve_seconds(self):
        ref = parse_call_start("2026-10-15T14:11:01+05:30")
        self.assertEqual(R(ref, day_kind="in_n_minutes", n=15), "2026-10-15T14:26:01+05:30")
        self.assertEqual(R(ref, day_kind="in_n_hours", n=2), "2026-10-15T16:11:01+05:30")

    def test_one_month_clamped(self):
        ref = parse_call_start("2026-01-31T10:00:00+05:30")
        self.assertEqual(R(ref, day_kind="in_n_months", n=1), "2026-02-28T11:00:00+05:30")
        self.assertEqual(R(ref, day_kind="next_month"), "2026-02-01T11:00:00+05:30")

    def test_window_uses_earliest_future(self):
        ref = parse_call_start("2026-10-17T18:05:01+05:30")
        opts = [{"day_kind": "date", "day_of_month": 5, "month": 11}, {"day_kind": "date", "day_of_month": 4, "month": 11}]
        self.assertEqual(fmt(resolve_earliest(opts, ref)), "2026-11-04T11:00:00+05:30")

    def test_offset(self):
        self.assertEqual(day_offset({"day_kind": "tomorrow", "hour": 2}, MON), 1)
        self.assertEqual(day_offset({"day_kind": "in_n_days", "n": 7}, MON), 7)


class TrainingCallbackPhrases(unittest.TestCase):
    """Spoken callback phrases from training calls resolve to their gold timestamps."""

    CASES = [
        ("2026-10-14T13:19:21+05:30", [{"day_kind": "tomorrow", "period": "evening"}], "2026-10-15T18:00:00+05:30"),
        ("2026-10-13T14:35:21+05:30", [{"day_kind": "tomorrow", "period": "afternoon"}], "2026-10-14T15:00:00+05:30"),
        ("2026-10-14T15:13:56+05:30", [{"day_kind": "weekday", "weekday": "friday"}], "2026-10-16T11:00:00+05:30"),
        ("2026-10-15T18:28:03+05:30", [{"day_kind": "date", "day_of_month": 26}], "2026-10-26T11:00:00+05:30"),
        ("2026-10-14T10:38:33+05:30", [{"day_kind": "date", "day_of_month": 22}], "2026-10-22T11:00:00+05:30"),
        ("2026-10-17T12:49:44+05:30", [{"day_kind": "weekday", "weekday": "wednesday"}], "2026-10-21T11:00:00+05:30"),
        ("2026-10-17T18:05:01+05:30", [{"day_kind": "date", "day_of_month": 4, "month": 11},
                                       {"day_kind": "date", "day_of_month": 5, "month": 11}], "2026-11-04T11:00:00+05:30"),
        ("2026-10-14T10:26:57+05:30", [{"day_kind": "day_after_tomorrow"}], "2026-10-16T11:00:00+05:30"),
        ("2026-10-17T12:36:14+05:30", [{"day_kind": "next_week"}], "2026-10-19T11:00:00+05:30"),
        ("2026-10-15T10:39:36+05:30", [{"day_kind": "today", "period": "evening"}], "2026-10-15T18:00:00+05:30"),
        ("2026-10-15T14:11:01+05:30", [{"day_kind": "in_n_minutes", "n": 15}], "2026-10-15T14:26:01+05:30"),
        ("2026-10-15T13:04:42+05:30", [{"day_kind": "tomorrow"}], "2026-10-16T11:00:00+05:30"),
        ("2026-10-16T12:49:09+05:30", [{"day_kind": "date", "day_of_month": 21}], "2026-10-21T11:00:00+05:30"),
    ]

    def test_cases(self):
        for start, opts, gold in self.CASES:
            with self.subTest(start=start, opts=opts):
                self.assertEqual(fmt(resolve_earliest(opts, parse_call_start(start))), gold)


if __name__ == "__main__":
    unittest.main()
