"""E1: validated ticket extraction with retry-with-feedback. Run:  python part_e_extract.py"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Return a dict: status, attempts, failure_reason, result, prompt_chars."""
    feedback, chars, reason = "", 0, None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as e:
            reason, detail = "parse", "the reply was not a JSON object (%s)" % type(e).__name__
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result, "prompt_chars": chars}
            reason, detail = "validation", "; ".join(problems)
        feedback = "Your previous response was invalid: %s. Reply with only the JSON object." % detail
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None, "prompt_chars": chars}


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)
    cleaned = [clean_for_prompt(t) for t in tickets["text"]]
    before, after = sum(len(t) for t in tickets["text"]), sum(len(t) for t in cleaned)
    json.dump({"chars_before": before, "chars_after": after, "reduction_pct": round(100 * (before - after) / before, 2)},
              open("outputs/prompt_cleaning.json", "w"), indent=2)
    trade, runs = [], {}
    for m in (1, 2, 3):
        res = [extract(tid, txt, m) for tid, txt in zip(tickets["ticket_id"], cleaned)]
        runs[m] = res
        acc = sum(r["status"] == "accepted" for r in res)
        trade.append({"max_attempts": m, "accepted": acc, "rejected": len(res) - acc,
                      "mean_attempts": round(sum(r["attempts"] for r in res) / len(res), 4),
                      "prompt_chars": sum(r["prompt_chars"] for r in res)})
    pd.DataFrame(trade).to_csv("outputs/extraction_tradeoff.csv", index=False)
    rows, agree, accepted = [], 0, 0
    for (_, t), r in zip(tickets.iterrows(), runs[2]):
        ok = r["status"] == "accepted"
        rows.append({"ticket_id": t["ticket_id"], "status": r["status"], "attempts": r["attempts"],
                     "failure_reason": r["failure_reason"], "issue_type": r["result"]["issue_type"] if ok else "",
                     "urgency": r["result"]["urgency"] if ok else ""})
        if ok:
            accepted += 1
            agree += r["result"]["issue_type"] == CATEGORY_TO_ISSUE[t["category"]]
    pd.DataFrame(rows).to_csv("outputs/extraction_results.csv", index=False)
    json.dump({"accepted": accepted, "issue_type_agreement": round(agree / accepted, 4)},
              open("outputs/extraction_quality.json", "w"), indent=2)
    print(pd.DataFrame(trade)); print(open("outputs/prompt_cleaning.json").read(), open("outputs/extraction_quality.json").read())


if __name__ == "__main__":
    main()
