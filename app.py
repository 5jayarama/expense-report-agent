"""Web demo, built to be hosted publicly.

Each visitor gets a private copy of the demo data, so nobody's actions affect
anyone else. Switching employees in the dropdown keeps the same data, so you
can submit as an employee and then approve as their manager.

Cost limits: each visitor can send MAX_MESSAGES messages, and the whole site
stops calling the AI after DAILY_CAP messages per day.

Run locally: python app.py, then open http://localhost:5000
"""
import calendar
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
    except Exception as e:
        logging.exception("request failed")
        reply = "Something went wrong talking to the AI. Please try again."
        if not os.environ.get("FLY_APP_NAME"):   # running locally: show the real error to the developer
            reply += f"\n\n(Local debug: {type(e).__name__}: {e})"
    return state(v, user_id, reply)


@app.get("/")
def index():
    trip_end = date.today() - timedelta(days=10)  # last day of the demo trip
    example = f"{calendar.month_abbr[trip_end.month]} {trip_end.day}"  # no strftime: its codes differ on Windows
    return render_template_string(PAGE, employees=EMPLOYEES, example_date=example)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Expense Report Agent</title>
<style>
  :root {
    --bg: #f3ead7; --surface: #fbf6ea; --surface-2: #f7efdc; --border: #e0d2b4;
    --text: #3a2e22; --muted: #7b6a55; --accent: #8a5a2b; --accent-dark: #6f4620;
    --approve: #4f7a45; --partial: #3e6b87; --suspicious: #b5761b; --reject: #a2453c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 16px/1.5 Georgia, "Iowan Old Style", "Palatino Linotype", serif; }
  .wrap { max-width: 760px; margin: 0 auto; padding: 2rem 1rem 3rem; }
  h1 { font-size: 1.9rem; margin: 0 0 .3rem; letter-spacing: .2px; }
  h2 { font-size: 1.2rem; margin: 2rem 0 .6rem; }
  a { color: var(--accent); }
  .lead { color: var(--muted); margin: 0 0 1rem; }
  .panel { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1rem 1.2rem; }
  details summary { cursor: pointer; font-weight: 600; }
  details ol { margin: .6rem 0 0; padding-left: 1.3rem; }
  details li { margin: .3rem 0; }
  [hidden] { display: none !important; }

  .bar { display: flex; flex-wrap: wrap; align-items: center; gap: .6rem; margin: 1.5rem 0 .8rem; }
  .bar label { color: var(--muted); }
  select, input { font: inherit; color: var(--text); background: var(--surface); border: 1px solid var(--border);
                  border-radius: 8px; padding: .45rem .6rem; }
  select:focus, input:focus { outline: 2px solid #d9b98c; outline-offset: 1px; }
  button { font: inherit; cursor: pointer; border-radius: 8px; padding: .45rem .9rem;
           border: 1px solid var(--accent); background: var(--accent); color: #fffaf0; }
  button:hover { background: var(--accent-dark); }
  button.quiet { background: transparent; color: var(--accent); }
  button.quiet:hover { background: var(--surface-2); }
  .counter { color: var(--muted); font-size: .85rem; margin-left: auto; cursor: help; }

  #log { min-height: 220px; max-height: 460px; overflow-y: auto; display: flex; flex-direction: column; gap: .6rem; }
  .msg { max-width: 85%; padding: .6rem .85rem; border-radius: 12px; white-space: pre-wrap; }
  .you { align-self: flex-end; background: #ead8b6; border-bottom-right-radius: 4px; }
  .bot { align-self: flex-start; background: #fffaf0; border: 1px solid var(--border); border-bottom-left-radius: 4px; }
  .welcome { color: var(--muted); text-align: center; margin: auto; max-width: 30rem; }
  .welcome p { margin: 0 0 .8rem; }
  .chips { display: flex; flex-wrap: wrap; justify-content: center; gap: .5rem; }
  .chip { background: var(--surface-2); color: var(--accent); border: 1px solid var(--border); border-radius: 999px;
          padding: .35rem .8rem; font-size: .9rem; }
  .chip:hover { background: #efe2c6; }
  .confirm { align-self: flex-start; background: #f6e6c4; border: 1px solid #dfc48f; border-radius: 10px;
             padding: .6rem .85rem; max-width: 85%; }
  .confirm .buttons { margin-top: .5rem; display: flex; gap: .5rem; }
  .thinking { color: var(--muted); font-style: italic; }
  form { display: flex; gap: .5rem; margin-top: .8rem; }
  form input { flex: 1; }

  .card { margin-top: .8rem; }
  .card-title { font-weight: 600; font-size: 1.05rem; }
  .meta { color: var(--muted); font-size: .9rem; }
  .item { border-left: 4px solid var(--border); background: #fffaf0; border-radius: 0 8px 8px 0;
          padding: .55rem .8rem; margin: .7rem 0; }
  .item.approve { border-color: var(--approve); } .item.partial { border-color: var(--partial); }
  .item.suspicious { border-color: var(--suspicious); } .item.reject { border-color: var(--reject); }
  .badge { display: inline-block; font-size: .8rem; font-weight: 600; margin: .15rem 0; }
  .approve .badge { color: var(--approve); } .partial .badge { color: var(--partial); }
  .suspicious .badge { color: var(--suspicious); } .reject .badge { color: var(--reject); }
  .reason { color: var(--muted); font-size: .9rem; }
  .item select, .item input, .decide input { display: block; width: 100%; margin-top: .4rem; }
  .decide { display: flex; flex-wrap: wrap; gap: .5rem; align-items: center; margin-top: 1rem; }
  .decide input { flex: 1; margin: 0; min-width: 12rem; }
  .warn { color: var(--reject); font-size: .9rem; }
</style></head>
<body><div class="wrap">

<h1>Expense Report Agent</h1>
<p class="lead">An AI agent that reviews employee expense reports. Code checks the company rules; the AI looks
  for unusual items the rules can't catch. Every report goes to a manager, who makes the final call.
  <a href="https://github.com/5jayarama/expense-report-agent">Source code</a></p>

<details class="panel" open><summary>Try it yourself</summary>
<ol>
  <li>As Sally, type "Check my conference trip report." The agent finds rule problems, such as hotels over
    the price limit and a bar tab, and the AI flags charges that don't fit the trip, like a kayak rental.</li>
  <li>Type "Add a $45 Uber from the airport on {{ example_date }}, I have the receipt." Click Confirm.</li>
  <li>Type "Remove the bar tab." Click Confirm.</li>
  <li>Type "Submit it. Add a note that the hotel was the only one near the conference." Click Confirm.
    The report goes to Bob with the AI's review.</li>
  <li>Switch to Bob. Decide whether to pay the suspicious charges, and override the hotel limit if you want.
    Then click Approve and pay, or Send back.</li>
  <li>Switch back to Sally and type "Show me John's report." The agent can't see it.</li>
</ol>
</details>

<div class="bar">
  <label for="user">Signed in as</label>
  <select id="user">{% for e in employees %}<option value="{{ e[0] }}">{{ e[1] }} ({{ e[2] }})</option>{% endfor %}</select>
  <button id="reset" type="button" class="quiet">Reset demo</button>
  <span id="remaining" class="counter"
        title="To keep costs down, each visitor can send a limited number of messages. Reset demo starts over."></span>
</div>

<div class="panel">
  <div id="log"></div>
  <form id="form"><input id="msg" placeholder="Ask the agent about your expense reports" autocomplete="off">
    <button>Send</button></form>
</div>

<h2 id="approvals-title" hidden>Reports waiting for your approval</h2>
<div id="approvals"></div>

</div>
<script>
const log = document.getElementById('log');
const userSelect = document.getElementById('user');
const EXAMPLES = {
  e101: ['Check my conference trip report', 'What are the expense rules?', 'List my reports'],
  e102: ['List my reports', 'What are the expense rules?'],
  e100: ["List my team's reports", 'What are the expense rules?'],
};

function el(tag, cls, text, parent) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

function button(parent, label, onclick, cls) {
  const b = el('button', cls || '', label, parent);
  b.type = 'button';
  b.onclick = onclick;
  return b;
}

async function post(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  return r.json();
}

function scrollDown() { log.scrollTop = log.scrollHeight; }

function clearWelcome() {
  const w = log.querySelector('.welcome');
  if (w) w.remove();
}

function showWelcome() {
  const name = userSelect.options[userSelect.selectedIndex].text.split(' ')[0];
  const isManager = userSelect.value === 'e100';
  const w = el('div', 'welcome', '', log);
  el('p', '', isManager
    ? `Hi ${name}. Reports from your team that need a decision are listed below the chat.`
    : `Hi ${name}. I can check your expense reports, add expenses, fix problems and submit to your manager.`, w);
  const chips = el('div', 'chips', '', w);
  for (const text of EXAMPLES[userSelect.value] || []) button(chips, text, () => send(text), 'chip');
}

function show(res) {
  if (res.error) { el('div', 'msg bot', 'Your session expired. Click Reset demo to start over.', log); return; }
  if (res.reply) { clearWelcome(); el('div', 'msg bot', res.reply, log); }
  if (res.remaining !== undefined) {
    document.getElementById('remaining').textContent = `${res.remaining} demo messages left`;
  }
  for (const p of res.pending || []) {
    clearWelcome();
    const box = el('div', 'confirm', '', log);
    el('div', '', p.summary, box);
    const buttons = el('div', 'buttons', '', box);
    button(buttons, 'Confirm', async () => { box.remove(); show(await post('/confirm', {action_id: p.id})); });
    button(buttons, 'Cancel', async () => { box.remove(); show(await post('/cancel', {action_id: p.id})); }, 'quiet');
  }
  scrollDown();

  const list = document.getElementById('approvals');
  list.innerHTML = '';
  document.getElementById('approvals-title').hidden = !(res.approvals || []).length;
  for (const r of res.approvals || []) list.appendChild(approvalCard(r));
}

const CHOICE_TEXT = {full: 'Pay in full', limit: 'Pay up to limit', none: "Don't pay"};

function approvalCard(r) {
  const card = el('div', 'panel card');
  el('div', 'card-title', `${r.id}  ${r.employee}: ${r.title}`, card);
  el('div', 'meta', r.purpose, card);
  if (r.note) el('div', 'meta', `Employee note: "${r.note}"`, card);
  if (r.ai_review !== 'ok') el('div', 'warn', 'The AI review was unavailable. Review every item.', card);

  const rows = [];
  for (const it of r.items) {
    const row = el('div', 'item ' + it.recommendation, '', card);
    el('div', '', `${it.date}  ·  ${it.merchant} (${it.category})  ·  ${it.amount}`, row);
    el('div', 'badge', it.label, row);
    for (const reason of it.reasons) el('div', 'reason', reason, row);
    if (it.ai_flag) el('div', 'reason', 'AI: ' + it.ai_flag, row);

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
    reason.placeholder = 'Reason (required when you change the recommendation)';
    reason.hidden = true;
    select.onchange = () => { reason.hidden = select.value === (it.default || select.value); };
    rows.push({it, select, reason});
  }

  const decide = el('div', 'decide', '', card);
  button(decide, 'Approve and pay', async () => {
    const choices = {};
    for (const {it, select, reason} of rows) choices[it.line_id] = {choice: select.value || null, reason: reason.value};
    show(await post('/approve', {report_id: r.id, choices}));
  });
  const why = el('input', '', '', decide);
  why.placeholder = 'Reason for sending back';
  button(decide, 'Send back', async () => show(await post('/reject', {report_id: r.id, reason: why.value})), 'quiet');
  return card;
}

async function send(text) {
  clearWelcome();
  el('div', 'msg you', text, log);
  const wait = el('div', 'msg bot thinking', 'Thinking...', log);
  scrollDown();
  const res = await post('/chat', {message: text});
  wait.remove();
  show(res);
}

async function login() {
  log.innerHTML = '';
  showWelcome();
  show(await post('/login', {user_id: userSelect.value}));
}

userSelect.onchange = login;
document.getElementById('reset').onclick = async () => { await post('/reset', {}); login(); };
document.getElementById('form').onsubmit = (e) => {
  e.preventDefault();
  const input = document.getElementById('msg');
  const text = input.value.trim();
  if (!text) return;
  input.value = '';
  send(text);
};
login();
</script>
</body></html>"""

if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", "5000")))