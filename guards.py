"""E3: input guard and rate limiter. Run:  python guards.py"""
import os
import re
from collections import deque

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
MAX_CHARS = 300


def guard(text):
    """First matching decision, in this order: empty, too_long, blocked_keyword, repeated_chars, allow."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:
        return "too_long"
    low = text.lower()
    if any(k in low for k in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text, flags=re.S):         # any character 8 or more times in a row
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls, self.window = max_calls, window_seconds
        self.allowed = deque()

    def allow(self, timestamp):
        """Allowed when fewer than max_calls allowed calls lie in the half-open interval (t - window, t]."""
        while self.allowed and self.allowed[0] <= timestamp - self.window:
            self.allowed.popleft()
        if len(self.allowed) < self.max_calls:
            self.allowed.append(timestamp)
            return True
        return False                                       # a denied call is not counted


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False, dtype=str)
    rows = []
    for _, t in tests.iterrows():
        got = guard(t["text"])
        rows.append({"test_id": t["test_id"], "expected": t["expected"], "got": got, "pass": got == t["expected"]})
    pd.DataFrame(rows).to_csv("outputs/guard_results.csv", index=False)
    rl = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame([{"index": i, "timestamp": ts, "allowed": rl.allow(ts)} for i, ts in enumerate(stamps)]) \
        .to_csv("outputs/rate_limit_results.csv", index=False)
    print(pd.DataFrame(rows)["pass"].all(), pd.read_csv("outputs/rate_limit_results.csv")["allowed"].tolist())


if __name__ == "__main__":
    main()
