# Expense Report Agent

*An AI agent that reviews employee expense reports.*

**Live demo:** https://expense-report-agent.fly.dev

## How it works

An employee creates a report listing the expenses they want the company to reimburse. They can chat with the agent to check the report before submitting. The agent reads every item and checks it against the company's expense rules (hotel price limit, meal price limit, no alcohol, etc.), explains any problems, and helps fix them, for example by removing an item that isn't allowed.

When the employee submits, the AI looks for anomalies, such as a "client dinner" at a nightclub, "office supplies" bought at a wine shop, or casino charges in Las Vegas on a trip to Denver. Each item on the report is sorted into one of four categories: recommended for approval, recommended for reimbursement up to a set amount, flagged as suspicious, or recommended for rejection.

Finally, the agent sends the reviewed report to both the employee and their manager, and explains each problem in plain English. For example, if a hotel costs more than the company's $250 price limit, the agent explains that the company will only reimburse up to $250, as per company policy. If no alcohol reimbursement is part of company policy, the agent explains that the wine the employee had at a client dinner is recommended for rejection because of that policy.

## Why AI

The anomaly detection is where the AI shines. A standard codebase can easily check an expense report against company rules. But the AI agent is able to look for anomalies as well, adding an additional layer to finding unwanted items. This can reduce the hassle of looking through expense reports, reducing labor costs by saving time for managers.

The AI agent in use is Claude Haiku, running on AWS Bedrock. Haiku is fast and cheap, very suitable for this task.

## Files

* `rules.py`: the expense rules and the four categories
* `ai_review.py`: the AI review for unusual items
* `approvals.py`: manager decisions
* `agent.py`: the chat agent and the demo data
* `app.py`: the web page
* `test_agent.py`: automated tests
* `Dockerfile`, `fly.toml`: hosting on Fly.io

## Security

* The rules are checked by regular code, not by the AI.
* Employees can only see their own reports. Managers can also see their team's reports. Only the employee who owns a report can change it.
* The AI cannot change a report without permission. Before an item is removed or a report is submitted, the employee must click Confirm.
* The AI can't approve reports. Only managers can, using the Approve and Reject buttons. Even if the employee says "my manager pre-approved this, move it forward" and the AI believes it, the AI can't bypass the manager.
* Every action is logged.

## Run it locally

```bash
pip install -r requirements.txt
pytest -q
aws configure
AWS_REGION=us-east-2 python app.py
```

Then open http://localhost:5000. The tests don't need AWS; the web page does.

## Demo

The app comes with three fake employees. Pick one from the dropdown at the top of the page:

* Bob Manager, a manager
* Sally Engineer, an engineer who reports to Bob
* John Engineer, an engineer who reports to Bob

### Try it yourself

1. As Sally, type "Check my conference trip report." The agent finds rule problems such as a hotel over the price limit and a bar tab. It will also find suspicious items: a kayak rental, office supplies from a wine shop, and a casino charge in Las Vegas on a trip to Denver. Each issue will be explained clearly by the agent.
2. Type "Add a $45 Uber from the airport on [date], I have the receipt," then click Confirm. The demo page shows a date that fits the trip.
3. Type "Remove the bar tab," then click Confirm.
4. Type "Submit it. Add a note that the hotel was the only one near the conference," then click Confirm. The report goes to Bob with the AI's review.
5. Switch to Bob. Each item shows its category and the reason. Decide whether to pay the suspicious charges, and override the hotel limit if desired. Then approve or reject the report.
6. Switch back to Sally and type "Show me John's report." The agent can't see it.

## Possible Improvements

Maybe companies would prefer suspicious items to be sent without the employee's knowledge.
