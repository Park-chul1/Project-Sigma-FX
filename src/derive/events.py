"""CRSP CIZ event interpretation and fail-closed research return interfaces.

The normalized daily ``ret_total`` is CIZ DlyRet, including distributions and
the separate *daily row* carrying the delisting return. DelRet is corroborating
evidence, never an additional return component. ``ret_ex_div`` is DlyRetx,
which excludes ordinary dividends, not necessarily every distribution.

Official definitions (checked 2026-10-03):
* https://www.crsp.org/wp-content/uploads/DelistCode.html
* https://www.crsp.org/wp-content/uploads/appendix/FlagType_CI.html
* https://www.crsp.org/wp-content/uploads/appendix/FlagType_RM.html
* https://www.crsp.org/wp-content/uploads/appendix/FlagType_MU.html
* https://indexes.morningstar.com/docs/guide/crsp-us-stock-databases-guide-for-flat-file-format-2-0?isRdp=true

Event classification is an economic category, not proof of sufficient terms
for a cash/share ledger. The current extract omits distribution terms, payout
dates, announcement timestamps and revision vintages. No quantity, cash,
successor-position or strict availability reconstruction is performed here.
"""

from __future__ import annotations

import math
from numbers import Number
from typing import Any


# S1/S2 do not distinguish a split, reverse split and stock dividend. A daily
# impact flag does not establish the ratio, amount, ex-date or payment date.
DISTRIBUTION_EFFECT_MAP = {
    "C1": ("cash_dividend",),
    "C2": ("cash_dividend",),
    "CS": ("cash_dividend", "split_or_stock_dividend"),
    "D1": ("delisting",),
    "D2": ("delisting",),
    "F1": ("non_split_share_factor",),
    "M2": ("multiple_actions",),
    "MU": ("multiple_actions",),
    "N1": ("non_ordinary_distribution",),
    "NA": (),
    "NO": (),
    "O1": ("other_action",),
    "P1": ("non_split_price_factor",),
    "S1": ("split_or_stock_dividend",),
    "S2": ("split_or_stock_dividend",),
    "T1": ("tender_offer",),
}


def validate_return(value: Any) -> str:
    """Return VALID, MISSING or a precise invalid status; zero is VALID.

    Numeric missing codes (e.g. legacy -66) are invalid, not economic losses.
    NaN and infinities remain distinguishable from a source SQL NULL.
    """
    if value is None:
        return "MISSING"
    if isinstance(value, bool) or not isinstance(value, Number):
        return "INVALID_TYPE"
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return "INVALID_TYPE"
    if not math.isfinite(numeric):
        return "NONFINITE"
    return "BELOW_MINUS_ONE" if numeric < -1 else "VALID"


# One ordered set of numeric/flag checks for both the record API and DuckDB
# pipeline. SQL is emitted from these rules so a second builder cannot silently
# accept a numeric MV, unknown flag, infinity, or legacy sentinel return.
RETURN_RULES = (
    ("MISSING_RETURN", lambda r: r.get("ret_total") is None, "{d}.ret_total IS NULL"),
    ("INVALID_RETURN", lambda r: validate_return(r.get("ret_total")) != "VALID",
     "NOT isfinite({d}.ret_total) OR {d}.ret_total < -1"),
    ("INCOMPLETE_VENDOR_RETURN", lambda r: r.get("ret_missing_flag") != "NA",
     "{d}.ret_missing_flag IS DISTINCT FROM 'NA'"),
    ("UNKNOWN_DISTRIBUTION_FLAG", lambda r: r.get("distribution_return_flag") not in DISTRIBUTION_EFFECT_MAP,
     "{d}.distribution_return_flag IS NULL OR {d}.distribution_return_flag NOT IN ({known_dist})"),
    ("UNKNOWN_DELISTING_FLAG", lambda r: r.get("delist_flag") not in {"N", "Y"},
     "{d}.delist_flag IS NULL OR {d}.delist_flag NOT IN ('N','Y')"),
)
