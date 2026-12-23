"""The answer vocabulary shared by both agents: field name -> meaning, plus typing and grounding."""
import re

FIELDS = {
    "hearing": "date of the court hearing",
    "filing_deadline": "date by which a filing is due",
    "responsible": "name of the person responsible for the matter, or who owns the task",
    "due": "date a task is due",
    "format": "document style to use for drafts, such as a letter, table or bullet list",
    "required_documents": "document types somebody must supply, comma separated",
    "notice_days": "ordinary notice period, in days",
    "exception_days": "shorter notice period under an exception, in days",
    "amount": "sum of money that was asked about",
    "summary": "short summary, only when a summary or update is requested",
    "other": "any other fact that was explicitly asked for",
}
DATES = {"hearing", "filing_deadline", "due"}
COURT_DATES = {"hearing", "filing_deadline"}
NUMBERS = {"notice_days", "exception_days"}
ANCHORS = {"hearing": "hearing|listed", "filing_deadline": r"\bfil(e|ed|ing)\b|deadline", "notice_days": "notice", "exception_days": "exception|emergency|urgent"}
ROLE = re.compile(r"^(the |a )?(lawyer|advocate|counsel|attorney|mr|ms|mrs|dr)\.? ", re.I)
ISO = re.compile(r"\d{4}-\d{2}-\d{2}")


def clean(field, value):
    """Turn model text into the typed value the adapter contract asks for."""
    if value is None or str(value).strip().lower() in ("", "null", "none", "unknown", "not confirmed", "n/a"):
        return None
    v = str(value).strip()
    if field in DATES:
        m = ISO.search(v)
        return m.group(0) if m else None
    if field in NUMBERS:
        m = re.search(r"\d+", v)
        return int(m.group(0)) if m else None
    if field == "required_documents":
        parts = re.split(r",|;|\band\b|\n", v.lower())
        return sorted({p.strip(" .") for p in parts if p.strip(" .")})
    if field == "responsible":
        return ROLE.sub("", v).strip(" .")
    if field == "format":
        return re.sub(r"^(a|an|the) ", "", v.strip(" ."))
    return v


def grounded(value, text):
    """Is the value literally present in the cited text? Free text only has its numbers and dates checked."""
    low = text.lower()
    if isinstance(value, list):
        return all(v in low for v in value)
    if isinstance(value, int):
        return re.search(rf"\b{value}\b", low) is not None
    v = str(value).lower()
    if len(v) <= 40:
        return all(w in low for w in re.findall(r"[a-z0-9\-]+", v))
    return all(n in low.replace(",", "") for n in re.findall(r"\d[\d\-]*\d|\d", v.replace(",", "")))


def off_subject(field, value, text):
    """The number may be right there and still be about something else: look at the sentence that holds it."""
    if field not in ANCHORS:
        return False
    holding = [x for x in re.split(r"(?<=[.;])\s+", text) if str(value).lower() in x.lower()]
    return bool(holding) and not any(re.search(ANCHORS[field], x, re.I) for x in holding)


ACTION_CUES = {"message": r"\b(send|email|dispatch|write to)\b.*\b(message|letter|email|reply|client)\b",
               "reminder": r"\b(create|set|add|execute|schedule|save)\b.*\breminder", "task": r"\b(create|add|assign|open)\b.*\btask"}


def requested_action(goal):
    """What the person asks to be done, read from their own words. Documents are never searched for this."""
    return next((k for k, rx in ACTION_CUES.items() if re.search(rx, goal, re.I)), "none")
