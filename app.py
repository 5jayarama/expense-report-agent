"""Web demo, built to be hosted publicly.

Each visitor gets a private copy of the demo data, so nobody's actions affect
anyone else. Switching employees in the dropdown keeps the same data, so you
can submit as an employee and then approve as their manager.

Cost limits: each visitor can send MAX_MESSAGES messages, and the whole site
stops calling the AI after DAILY_CAP messages per day.

Run locally: python app.py, then open http://localhost:5000
"""
import logging
import os
import secrets
import threading
from collections import OrderedDict
from datetime import date, timedelta

from flask import Flask, jsonify, render_template_string, request, session

from agent import EMPLOYEES, build_agent, connect
from approvals import DecisionError, approve, pending_for_manager, reject

logging.basicConfig(level=logging.INFO, format="%(message)s")
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

MAX_MESSAGES = int(os.environ.get("MAX_MESSAGES", "30"))
DAILY_CAP = int(os.environ.get("DAILY_CAP", "200"))
MAX_VISITORS = 300                     # oldest visitor's data is dropped past this

visitors = OrderedDict()               # visitor id -> {"db", "agents", "messages"}
usage = {"day": date.today(), "messages": 0}
lock = threading.Lock()


def visitor():
    """This browser's private demo data, created on first visit."""
    vid = session.get("vid")
    with lock:
        if vid not in visitors:
            vid = session["vid"] = secrets.token_hex(16)
            visitors[vid] = {"db": connect(), "agents": {}, "messages": 0}
            while len(visitors) > MAX_VISITORS:
                visitors.popitem(last=False)
        visitors.move_to_end(vid)
        return visitors[vid]


def over_limit(v):
    with lock:
        if usage["day"] != date.today():
            usage.update(day=date.today(), messages=0)
        if v["messages"] >= MAX_MESSAGES:
            return f"Demo limit reached ({MAX_MESSAGES} messages). Click Reset demo to start over."
        if usage["messages"] >= DAILY_CAP:
            return "The demo has reached its daily limit. Please try again tomorrow."
        v["messages"] += 1
        usage["messages"] += 1
        return None


def state(v, user_id, reply=None):
    """Reply text, actions waiting for Confirm, and reports waiting for this manager."""
    agent = v["agents"][user_id]
    pending = [{"id": k, "summary": s[2]} for k, s in agent.pending.items()]
    return jsonify(reply=reply, pending=pending, approvals=pending_for_manager(v["db"], user_id),
                   remaining=max(MAX_MESSAGES - v["messages"], 0))


@app.post("/login")
def login():
    user_id = (request.json or {}).get("user_id")
    if user_id not in {e[0] for e in EMPLOYEES}:
        return jsonify(error="unknown user"), 400
    v = visitor()
    session["user_id"] = user_id
    if user_id not in v["agents"]:
        v["agents"][user_id] = build_agent(v["db"], user_id)
    return state(v, user_id)


@app.post("/reset")
def reset():
    session.pop("vid", None)
    return jsonify(ok=True)


@app.post("/<action>")
def act(action):
    v, user_id = visitor(), session.get("user_id")
    agent = v["agents"].get(user_id)
    if agent is None:
        return jsonify(error="not signed in"), 401
    body = request.json or {}
    try:
        if action == "chat":
            reply = over_limit(v) or agent.ask(str(body.get("message", ""))[:1000])
        elif action == "confirm":
            reply = agent.confirm(body.get("action_id", ""))
        elif action == "cancel":
            reply = agent.cancel(body.get("action_id", ""))
        elif action == "approve":
            reply = approve(v["db"], user_id, str(body.get("report_id")), body.get("choices") or {})
        elif action == "reject":
            reply = reject(v["db"], user_id, str(body.get("report_id")), str(body.get("reason", "")))
        else:
            return jsonify(error="not found"), 404
    except DecisionError as e:
        reply = f"Error: {e}"
    except Exception:
        logging.exception("request failed")
        reply = "Something went wrong talking to the AI. Please try again."
    return state(v, user_id, reply)


@app.get("/")
def index():
    example = (date.today() - timedelta(days=10)).strftime("%b %-d")  # last day of the demo trip
    return render_template_string(PAGE, employees=EMPLOYEES, example_date=example)


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Expense Report Agent</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; }
  #log { border: 1px solid #ddd; border-radius: 8px; padding: 1rem; height: 380px; overflow-y: auto; background: #fafafa; }
  .you { text-align: right; margin: .5rem 0; }
  .bot { white-space: pre-wrap; margin: .5rem 0; }
  .confirm { background: #fff4d6; border: 1px solid #e8c768; border-radius: 6px; padding: .5rem; margin: .5rem 0; }
  .card { border: 1px solid #cfd8e3; border-radius: 6px; padding: .5rem; margin: .4rem 0; background: #f4f8fc; }
  .problem { color: #9a3412; font-size: .9rem; }
  [hidden] { display: none !important; }
  .title { font-weight: 600; }
  .item { border-left: 4px solid #9ca3af; padding: .3rem .6rem; margin: .5rem 0; background: #fff; }
  .item.approve { border-color: #16a34a; } .item.partial { border-color: #2563eb; }
  .item.suspicious { border-color: #d97706; } .item.reject { border-color: #dc2626; }
  .label { font-size: .85rem; font-weight: 600; }
  .item select, .item input, .actions input { display: block; margin-top: .3rem; width: 100%; padding: .3rem; }
  .actions { margin-top: .5rem; }
  .intro { color: #444; }
  .small { color: #777; font-size: .85rem; }
  form { display: flex; gap: .5rem; margin-top: .75rem; }
  input { flex: 1; padding: .5rem; }
  button { padding: .5rem .9rem; margin-left: .3rem; }
</style></head>
<body>
<h2>Expense Report Agent</h2>
<p class="intro">An AI agent that reviews employee expense reports. Code checks the company rules; the AI
  looks for unusual items the rules can't catch. Every report goes to a manager, who makes the final call.
  <a href="https://github.com/5jayarama/expense-report-agent">Source code</a></p>
<details class="intro" open><summary>Try it yourself</summary>
<ol>
  <li>As Sally, type "Check my conference trip report." The agent finds rule problems, such as hotels over
    the price limit and a bar tab, and the AI flags charges that don't fit the trip, like a kayak rental.</li>
  <li>Type "Add a $45 Uber from the airport on {{ example_date }}, I have the receipt." Click Confirm.</li>
  <li>Type "Remove the bar tab." Click Confirm.</li>
  <li>Type "Submit it. Add a note that the hotel was the only one near the conference." Click Confirm.
    The report goes to Bob with the AI's review.</li>
  <li>Switch to Bob. Decide whether to pay the suspicious charges, and override the hotel limit if you want.
    Then approve or reject the report.</li>
  <li>Switch back to Sally and type "Show me John's report." The agent can't see it.</li>
</ol>
</details>
<p>Signed in as
  <select id="user">{% for e in employees %}<option value="{{ e[0] }}">{{ e[1] }} ({{ e[2] }})</option>{% endfor %}</select>
  <button id="reset" type="button">Reset demo</button>
  <span id="remaining" class="small"></span>
</p>
<div id="log"></div>
<form id="form"><input id="msg" placeholder="e.g. Check my conference trip report" autocomplete="off"><button>Send</button></form>
<h3 id="approvals-title" hidden>Reports waiting for your approval</h3>
<div id="approvals"></div>

<script>
const log = document.getElementById('log');

function el(tag, cls, text, parent) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

function button(parent, label, onclick) {
  el('button', '', label, parent).onclick = onclick;
}

async function post(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  return r.json();
}

function show(res) {
  if (res.error) { el('div', 'bot', 'Session expired. Click Reset demo.', log); return; }
  if (res.reply) el('div', 'bot', res.reply, log);
  if (res.remaining !== undefined) document.getElementById('remaining').textContent = res.remaining + ' messages left';

  for (const p of res.pending || []) {
    const box = el('div', 'confirm', p.summary + ' ', log);
    button(box, 'Confirm', async () => { box.remove(); show(await post('/confirm', {action_id: p.id})); });
    button(box, 'Cancel', async () => { box.remove(); show(await post('/cancel', {action_id: p.id})); });
  }
  log.scrollTop = log.scrollHeight;

  const list = document.getElementById('approvals');
  list.innerHTML = '';
  document.getElementById('approvals-title').hidden = !(res.approvals || []).length;
  for (const r of res.approvals || []) list.appendChild(approvalCard(r));
}

const CHOICE_TEXT = {full: 'Pay in full', limit: 'Pay up to limit', none: "Don't pay"};

function approvalCard(r) {
  const card = el('div', 'card');
  el('div', 'title', `${r.id} ${r.employee}: ${r.title}`, card);
  el('div', 'small', r.purpose, card);
  if (r.note) el('div', 'small', `Employee note: "${r.note}"`, card);
  if (r.ai_review !== 'ok') el('div', 'problem', 'AI review was unavailable. Review every item.', card);

  const rows = [];
  for (const it of r.items) {
    const row = el('div', 'item ' + it.recommendation, '', card);
    el('div', '', `${it.date}  ${it.merchant} (${it.category})  ${it.amount}`, row);
    el('div', 'label', it.label, row);
    for (const reason of it.reasons) el('div', 'small', reason, row);
    if (it.ai_flag) el('div', 'small', 'AI: ' + it.ai_flag, row);

    const select = el('select', '', '', row);
    if (it.default === null) el('option', '', 'Decide...', select).value = '';
    for (const c of ['full', 'limit', 'none']) {
      if (c === 'limit' && !it.has_limit) continue;
      const label = CHOICE_TEXT[c] + (c === 'full' ? ` (${it.amount})` : c === 'limit' ? ` (${it.limit})` : '');
      const opt = el('option', '', label, select);
      opt.value = c;
      if (c === it.default) opt.selected = true;
    }
    const reason = el('input', '', '', row);
    reason.placeholder = 'Reason (required if you change the recommendation)';
    reason.hidden = true;
    select.onchange = () => { reason.hidden = select.value === (it.default || select.value); };
    rows.push({it, select, reason});
  }

  const actions = el('div', 'actions', '', card);
  button(actions, 'Approve', async () => {
    const choices = {};
    for (const {it, select, reason} of rows) choices[it.line_id] = {choice: select.value || null, reason: reason.value};
    show(await post('/approve', {report_id: r.id, choices}));
  });
  const why = el('input', '', '', actions);
  why.placeholder = 'Reason to reject';
  button(actions, 'Reject', async () => show(await post('/reject', {report_id: r.id, reason: why.value})));
  return card;
}

async function login() {
  log.innerHTML = '';
  show(await post('/login', {user_id: document.getElementById('user').value}));
}

document.getElementById('user').onchange = login;
document.getElementById('reset').onclick = async () => { await post('/reset', {}); login(); };
login();

document.getElementById('form').onsubmit = async (e) => {
  e.preventDefault();
  const input = document.getElementById('msg');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  el('div', 'you', text, log);
  const wait = el('div', 'bot', '...', log);
  const res = await post('/chat', {message: text});
  wait.remove();
  show(res);
};
</script>
</body></html>"""

if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", "5000")))
