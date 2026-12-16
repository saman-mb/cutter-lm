from __future__ import annotations

from typing import Any

VALID_CURRENCIES = {"USD", "EUR", "GBP", "JPY"}
DATE_LEN = 10


def check_sample(record: dict[str, Any], parsed: dict[str, Any]) -> tuple[bool, str]:
    """Enforce the receipt-parsing contract: totals, currency, and item shape."""
    merchant = str(parsed.get("merchant", "")).strip()
    if not merchant:
        return False, "missing_merchant"

    currency = parsed.get("currency")
    if currency not in VALID_CURRENCIES:
        return False, f"invalid_currency:{currency}"

    total = parsed.get("total")
    if total is not None:
        if not isinstance(total, (int, float)) or isinstance(total, bool):
            return False, f"total_not_numeric:{total!r}"
        if total < 0:
            return False, f"negative_total:{total}"

    date = parsed.get("date")
    if date is not None:
        if not isinstance(date, str) or len(date) != DATE_LEN:
            return False, f"bad_date:{date!r}"

    items = parsed.get("line_items")
    if items is not None:
        if not isinstance(items, list):
            return False, "line_items_not_array"
        for index, item in enumerate(items):
            if not isinstance(item, dict) or not str(item.get("name", "")).strip():
                return False, f"line_item_missing_name:{index}"
            price = item.get("price")
            if not isinstance(price, (int, float)) or isinstance(price, bool) or price < 0:
                return False, f"line_item_bad_price:{index}"

    if str(record.get("category", "")) == "missing_total" and total is not None:
        return False, f"missing_total_category_but_total_set:{total}"

    return True, "ok"