"""Manager decisions. Called by the web app's buttons. No AI tool reaches this file.

A manager approves or rejects each submitted report. Approving pays each
item's recommended amount unless the manager overrides it with a reason.
Items the AI flagged have no default, so the manager must decide on each one.
"""
import json

from rules import DEFAULT_CHOICE, LABELS, audit, load_items, usd


def store_review(db, report_id, items, status):
    """Freeze each item's category and reasons at submit time, so the manager sees exactly what was reviewed."""
    for i in items:
        db.execute("UPDATE line_items SET rec_category = ?, cap_cents = ?, rec_reasons = ?, ai_flag = ?, "
                   "paid_cents = NULL, manager_reason = NULL WHERE id = ?",
                   (i["category"], i["cap_cents"], json.dumps(i["reasons"]), i["ai_flag"], i["id"]))
    db.execute("UPDATE reports SET ai_review = ? WHERE id = ?", (status, report_id))


class DecisionError(Exception):
    pass


def pending_for_manager(db, manager_id):
    """Submitted reports from this manager's team, with the review frozen at submit time."""
    reports = db.execute(
        "SELECT r.*, e.name FROM reports r JOIN employees e ON e.id = r.employee_id "
        "WHERE e.manager_id = ? AND r.status = 'pending_approval' ORDER BY r.id", (manager_id,)).fetchall()
    out = []
    for r in reports:
        items = [{"line_id": i["id"], "date": i["spent_on"], "merchant": i["merchant"], "category": i["category"],
                  "amount": usd(i["amount_cents"]), "limit": usd(i["cap_cents"]),
                  "has_limit": i["cap_cents"] < i["amount_cents"], "recommendation": i["rec_category"],
                  "label": LABELS[i["rec_category"]], "reasons": json.loads(i["rec_reasons"]),
                  "ai_flag": i["ai_flag"], "default": DEFAULT_CHOICE[i["rec_category"]]}
                 for i in load_items(db, r["id"])]
        out.append({"id": r["id"], "title": r["title"], "employee": r["name"], "purpose": r["purpose"],
                    "note": r["employee_note"], "ai_review": r["ai_review"], "items": items})
    return out


def _load_for_decision(db, manager_id, report_id):
    rep = db.execute(
        "SELECT r.status, e.manager_id FROM reports r JOIN employees e ON e.id = r.employee_id WHERE r.id = ?",
        (report_id,)).fetchone()
    if rep is None or rep["manager_id"] != manager_id:   # direct manager only, which also blocks self-approval
        raise DecisionError("Report not found.")
    if rep["status"] != "pending_approval":
        raise DecisionError("Report is not waiting for approval.")


def approve(db, manager_id, report_id, choices):
    """choices: {line_id: {"choice": "full" | "limit" | "none", "reason": str}}.
    Items without a choice get the recommended default. Changing a default needs a reason.
    Flagged items have no default, so the manager must decide on each one."""
    _load_for_decision(db, manager_id, report_id)
    choices = {int(k): v for k, v in (choices or {}).items()}
    decisions = []
    for i in load_items(db, report_id):
        default = DEFAULT_CHOICE[i["rec_category"]]
        picked = choices.get(i["id"], {})
        choice, reason = picked.get("choice") or default, str(picked.get("reason") or "").strip()[:200]
        if choice is None:
            raise DecisionError(f"Decide whether to pay {i['merchant']} (flagged as suspicious).")
        if choice not in ("full", "limit", "none"):
            raise DecisionError("Invalid choice.")
        if choice == "limit" and i["rec_category"] == "reject":
            raise DecisionError(f"{i['merchant']} has no limit to pay up to.")
        if default is not None and choice != default and not reason:
            raise DecisionError(f"Give a reason for changing the recommendation for {i['merchant']}.")
        paid = {"full": i["amount_cents"], "limit": i["cap_cents"], "none": 0}[choice]
        decisions.append((paid, reason or None, i["id"], choice != default))
    for paid, reason, line_id, overridden in decisions:
        db.execute("UPDATE line_items SET paid_cents = ?, manager_reason = ? WHERE id = ?", (paid, reason, line_id))
        if overridden:
            audit("manager_override", report=report_id, line=line_id, by=manager_id, paid=paid, reason=reason)
    db.execute("UPDATE reports SET status = 'approved', decided_by = ?, decision_note = NULL WHERE id = ?",
               (manager_id, report_id))
    db.commit()
    total = sum(d[0] for d in decisions)
    audit("approved", report=report_id, by=manager_id, paid=total)
    return f"Approved {report_id}. Paying {usd(total)}."


def reject(db, manager_id, report_id, reason):
    """The "Send back" button: returns the report to the employee to fix and resubmit."""
    _load_for_decision(db, manager_id, report_id)
    if not reason.strip():
        raise DecisionError("A reason is required to send a report back.")
    db.execute("UPDATE reports SET status = 'rejected', decided_by = ?, decision_note = ? WHERE id = ?",
               (manager_id, reason.strip()[:300], report_id))
    db.commit()
    audit("rejected", report=report_id, by=manager_id)
    name = db.execute("SELECT e.name FROM reports r JOIN employees e ON e.id = r.employee_id WHERE r.id = ?",
                      (report_id,)).fetchone()["name"]
    return f"Sent back {report_id} to {name}."