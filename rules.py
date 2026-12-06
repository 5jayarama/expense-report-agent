"""Expense rules. Plain code: limits and rejections never depend on the AI.

Every item ends up in exactly one of four categories:
  approve     paid in full
  partial     paid up to a limit (hotel, meals)
  reject      not paid (alcohol, missing receipt, too old)
  suspicious  passed the rules, but the AI flagged it (see ai_review.py)
"""
import json
import logging
import time
from datetime import date

log = logging.getLogger("audit")


def audit(event, **fields):
    """One JSON line per action."""
    log.info(json.dumps({"ts": round(time.time(), 3), "event": event, **fields}))


def usd(cents):
    return f"${cents / 100:,.2f}"


def load_items(db, report_id):
    return [dict(r) for r in db.execute("SELECT * FROM line_items WHERE report_id = ? ORDER BY id", (report_id,))]


CATEGORIES = ["airfare", "hotel", "meal", "ground", "alcohol", "office", "other"]
MEAL_LIMIT = 7_500      # cents per person
HOTEL_LIMIT = 25_000    # cents per night

POLICY = [
    "Meals: reimbursed up to $75 per person.",
    "Hotels: reimbursed up to $250 per night.",
    "Alcohol is not reimbursable.",
    "Receipts are required for any item of $25 or more.",
    "Expenses must be submitted within 60 days.",
    "An AI also reviews every report for unusual items, like personal expenses.",
    "Every report is approved or rejected by your manager.",
]


def recommend(item, ai_flag=None, today=None):
    """Sort one item into exactly one category: approve, partial (pay up to a limit), suspicious, or reject.
    The rules decide first. Only items the rules approved can become suspicious."""
    today = today or date.today()
    amount, cap, reasons, rejected = item["amount_cents"], item["amount_cents"], [], False

    if item["category"] == "meal" and amount > MEAL_LIMIT * item["attendees"]:
        cap = MEAL_LIMIT * item["attendees"]
        reasons.append(f"Meals are reimbursed up to $75 per person, so up to {usd(cap)}.")
    if item["category"] == "hotel" and amount > HOTEL_LIMIT:
        cap = HOTEL_LIMIT
        reasons.append("Hotels are reimbursed up to $250 per night.")
    if item["category"] == "alcohol":
        rejected = True
        reasons.append("Alcohol is not reimbursable.")
    if amount >= 2_500 and not item["has_receipt"]:
        rejected = True
        reasons.append(f"A receipt is required for {usd(amount)}.")
    if (today - date.fromisoformat(item["spent_on"])).days > 60:
        rejected = True
        reasons.append("This expense is older than 60 days.")

    if rejected:
        category = "reject"
    elif cap < amount:
        category = "partial"
    else:
        category = "approve"

    # The AI only reviews items the rules approved, so an item is never caught twice.
    if category == "approve" and ai_flag:
        category = "suspicious"
    else:
        ai_flag = None
    return {"category": category, "cap_cents": cap, "reasons": reasons, "ai_flag": ai_flag}


def recommend_all(items, flags):
    return [{**item, **recommend(item, flags.get(item["id"]))} for item in items]


LABELS = {"approve": "Recommended for approval", "partial": "Recommended for reimbursement up to a limit",
          "suspicious": "Flagged as suspicious", "reject": "Recommended for rejection"}

# What the manager pays by default for each category. Suspicious items have no default.
DEFAULT_CHOICE = {"approve": "full", "partial": "limit", "reject": "none", "suspicious": None}
