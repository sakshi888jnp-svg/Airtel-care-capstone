"""E1: the extraction contract is defined once and used both to write the prompt and to check the reply."""
import json

ISSUE_TYPES = ["billing", "technical", "cancellation", "other"]
URGENCIES = ["urgent", "normal", "low"]

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False, "allowed": ISSUE_TYPES},
    "urgency": {"type": "string", "nullable": False, "allowed": URGENCIES},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, contract (serialised from CONTRACT), optional feedback, and MESSAGE: <text> as the last line."""
    lines = ["Write only valid JSON following this contract:", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict json.loads. No repairing: a reply wrapped in a code fence is a parse failure."""
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    return obj


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def check(result):
    """Return the list of problems (empty list = valid)."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s" % (key, rule["type"]))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems
