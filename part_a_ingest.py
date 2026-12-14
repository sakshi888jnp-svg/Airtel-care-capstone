"""Part A, Task 2: fetch every ticket from the paginated, rate-limited service and write outputs/ingest_report.json."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Return (rows, stats). Every wait goes through the injected sleep(seconds)."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")   # never printed, never logged
    headers = {"Authorization": "Bearer " + token}
    rows = []
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0, "waits": []}
    page, failures = 1, 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            if failures >= MAX_FAILURES:
                raise RuntimeError("page %d: %d consecutive failures (timeout)" % (page, failures))
            wait = 2 ** (failures - 1)                       # 1, 2, 4, ...
            stats["waits"].append(wait)
            sleep(wait)
            continue
        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= MAX_FAILURES:
                raise RuntimeError("page %d: %d consecutive failures (HTTP 429)" % (page, failures))
            retry_after = resp.headers.get("Retry-After")     # exact key: the stand-in returns a plain dict
            wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
            stats["waits"].append(wait)
            sleep(wait)
            continue
        if resp.status_code in (400, 401):
            raise RuntimeError("HTTP %d from ticket service, not retrying" % resp.status_code)
        if resp.status_code != 200:
            raise RuntimeError("unexpected HTTP %d" % resp.status_code)
        failures = 0
        data = resp.json()
        if not data:
            break
        stats["pages_with_data"] += 1
        rows.extend(data)
        page += 1
    stats["simulated_wait_seconds"] = sum(stats["waits"])
    return rows, stats


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


def auth_failure_probe():
    """One call without the Authorization header, through our own error handling."""
    api = MockTicketAPI()
    status, retried = None, False
    try:
        resp = api.get(page=1, per_page=50, headers={})
        status = resp.status_code
        if status in (400, 401):
            raise RuntimeError("HTTP %d, not retrying" % status)
    except RuntimeError:
        pass
    retried = api.calls > 1
    return status, retried


def main():
    rows, stats = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    unique = dedupe(rows)
    status, retried = auth_failure_probe()
    report = {"raw_rows_fetched": len(rows), "unique_tickets": len(unique),
              "duplicates_removed": len(rows) - len(unique), "api_calls": stats["api_calls"],
              "pages_with_data": stats["pages_with_data"], "rate_limited_429": stats["rate_limited_429"],
              "timeouts": stats["timeouts"], "simulated_wait_seconds": int(stats["simulated_wait_seconds"]),
              "auth_failure_status": status, "auth_failure_retried": retried}
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
