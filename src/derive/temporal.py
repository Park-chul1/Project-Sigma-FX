"""US trading sessions for validating each CRSP monthly partition."""
from __future__ import annotations

from datetime import date, datetime, timedelta


DateLike = str | date


def _date(value: DateLike) -> date:
    if isinstance(value, datetime):
        raise TypeError("Supply a session date, not a datetime")
    return date.fromisoformat(value) if isinstance(value, str) else value


class SessionCalendar:
    """Bounded exchange calendar with explicit errors instead of weekday guesses."""

    def __init__(self, start: DateLike, end: DateLike, name: str = "XNYS"):
        if name != "XNYS":
            raise ValueError("Only XNYS is currently supported")
        import exchange_calendars

        self.name = name
        start, end = _date(start), _date(end)
        if start > end:
            raise ValueError("Calendar start must not follow end")
        self._calendar = exchange_calendars.get_calendar(name, start=start.isoformat(), end=end.isoformat())
        self.sessions = [value.date() for value in self._calendar.sessions]
        self._positions = {value: index for index, value in enumerate(self.sessions)}

    def position(self, session: DateLike) -> int:
        session = _date(session)
        if session not in self._positions:
            raise ValueError(f"{session} is not a covered {self.name} trading session")
        return self._positions[session]

    def shift(self, session: DateLike, count: int) -> date:
        position = self.position(session) + count
        if not 0 <= position < len(self.sessions):
            raise ValueError(f"Insufficient calendar coverage to shift {session} by {count} sessions")
        return self.sessions[position]

    def open_at(self, session: DateLike) -> datetime:
        self.position(session)
        return self._calendar.session_open(_date(session).isoformat()).to_pydatetime()

    def close_at(self, session: DateLike) -> datetime:
        self.position(session)
        return self._calendar.session_close(_date(session).isoformat()).to_pydatetime()

    def decision_at(self, session: DateLike, decision: str = "after_close") -> datetime:
        if decision == "after_close":
            return self.close_at(session) + timedelta(minutes=60)
        if decision == "preopen":
            return self.open_at(session) - timedelta(minutes=1)
        raise ValueError("decision must be after_close or preopen")

    def available_at(self, observation_date: DateLike, lag: int = 1) -> datetime:
        _positive_integer(lag, "lag", zero=True)
        return self.close_at(self.shift(observation_date, lag)) + timedelta(minutes=30)

    def latest_observable_session(self, decision_date: DateLike, *, lag: int = 1,
                                  decision: str = "after_close") -> date:
        self.decision_at(decision_date, decision)
        _positive_integer(lag, "lag", zero=True)
        return self.shift(decision_date, -lag - int(decision == "preopen"))

    def rows(self, start: DateLike, end: DateLike, *, availability_lag_sessions: int = 1,
             decision: str = "after_close") -> list[dict[str, Any]]:
        start, end = _date(start), _date(end)
        if start > end:
            raise ValueError("Schedule start must not follow end")
        return [
            {"date": session, "session_index": position,
             "open_at": self.open_at(session), "close_at": self.close_at(session),
             "decision_time": self.decision_at(session, decision),
             "available_at": self.available_at(session, availability_lag_sessions)}
            for position, session in enumerate(self.sessions) if start <= session <= end
        ]
