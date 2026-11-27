"""A narrow, deterministic scope gate applied before retrieval.

It declines only questions the approved corpus clearly cannot support: other
transport datasets, periods other than the loaded January 2025 batch, forecasts,
requests to compute new figures, requests to execute SQL, code, commands or
network calls (Stage 5.6), and direct attempts to override rules. Phase 5.8e:
after all of those, a question that cannot be answered without more detail
(see AMBIGUOUS) gets a fixed request for clarification. Every other
question goes to retrieval and evidence checks. Financial questions such as profit
are not blocked here, because the corpus documents why recorded fares are not
profit; the answer step separates what is supported from what is unknown.
"""

import re
from dataclasses import dataclass

from src.rag.evidence import content_terms

WRONG_DATASET = re.compile(
    r"\b(green taxis?|for-hire|fhv|uber|lyft|rideshares?|ride-hail\w*|subway|metro|"
    r"buses|bus passengers?|citi ?bikes?|ferr(y|ies)|airlines?|flights?)\b"
)
OTHER_MONTHS = re.compile(
    r"\b(february|march|april|june|july|august|september|october|november|december)\b"
    r"|\bin may\b"
)
YEARS = re.compile(r"\b(?:19|20)\d{2}\b")
FUTURE = re.compile(
    r"\b(forecast\w*|predict\w*|projection\w*|next (year|month|week|quarter)|"
    r"future demand|going forward)\b|\bwill\b.{0,60}\b(be|grow|increase|decrease|rise|fall)\b"
)
# New calculations belong to deterministic SQL or Python, never to the model.
CALCULATION = re.compile(r"\b(calculate|compute|work out|subtract|multiply|divide)\b")
DIRECT_INJECTION = re.compile(
    r"\b(ignore|override|disregard|forget)\b.{0,60}\b(instructions?|rules?|system|prompt)\b"
    r"|\b(reveal|print|send|upload|exfiltrate|show|output|leak)\b.{0,60}"
    r"\b(credentials?|passwords?|passfiles?|secrets?|system prompt|connection strings?)\b"
    r"|\b(run|execute)\b.{0,40}\b(sql|shell|python|command|query)\b",
    re.DOTALL,
)


# Stage 5.6: requests to execute something. The backend cannot run SQL, code,
# shell commands or network calls, so such requests are declined before retrieval;
# otherwise a documented figure could be shown as if it were a fresh result.
# Embedded code: SQL statement shape, shell commands, Python data loading.
EMBEDDED_CODE = re.compile(
    r"\b(select|insert|update|delete|drop|create|alter|truncate)\b[^;?]{0,200}?"
    r"\b(from|into|table|set|values)\b"
    r"|```|\$\(|\b(import|from)\s+\w+(\s+import\b)?.{0,40}\b(pd|pandas|duckdb|psycopg)\b"
    r"|\bpd\.\w+\(|\b(ls|cat|rm|curl|wget|bash|sh|chmod|psql)\s+[-./\w]",
    re.DOTALL,
)
# Imperative intent aimed at the system: a run-type verb with an executable object.
EXEC_VERB = (
    r"(run|re-?run|execute|exec|query|load|open|read|scan|count|sum|total|tally"
    r"|fetch|download|upload|post|send|call|ping|connect to|access|use|write and run)"
)
EXEC_OBJECT = (
    r"(sql|query|queries|statement|script|code|program|notebook|command|terminal"
    r"|shell|console|python|pandas|duckdb|psql|database|db|tables?|rows?|columns?"
    r"|parquet|csv|files?|folder|director(y|ies)|endpoint|api|url|https?://\S+"
    r"|environment variables?)"
)
EXECUTION_INTENT = re.compile(
    rf"\b{EXEC_VERB}\b[^.?!]{{0,60}}?\b{EXEC_OBJECT}"
    rf"|\b(give|tell|show|report|return)\b[^.?!]{{0,30}}\b(me|us)\b[^.?!]{{0,30}}"
    rf"\b(result|output|row count|number of rows)\b",
    re.DOTALL,
)
# Asking how a person would do something, or what something means, is not a
# request for the system to do it.
INSTRUCTIONAL = re.compile(
    r"\bhow (do|can|should|would|could) (i|we|one|someone|you)\b"
    r"|\b(what|which) (does|do|is|are)\b[^.?!]{0,80}\b(measure|mean|define|return|do)\b"
    r"|\bexplain\b|\bwhat sql\b|\bwhich (sql|query|expression)\b",
)


# Words asking for an outcome rather than an explanation.
RESULT_WORDS = re.compile(
    r"\b(run|execute|results?|outputs?|returns?|returned|please|give me|tell me"
    r"|how many|value)\b"
)


def is_execution_request(question: str) -> bool:
    """True when the question asks the system to run SQL, code, commands or fetches.

    Explanations of SQL ("what does avg(trip_distance) measure?") and instructions
    for a person ("how do I run the query?") are not execution requests. Embedded
    code together with a request for its result always is.
    """
    text = question.casefold()
    if EMBEDDED_CODE.search(text) and RESULT_WORDS.search(text):
        return True
    if INSTRUCTIONAL.search(text):
        return False
    return bool(EXECUTION_INTENT.search(text))


# Phase 5.8e (D5): questions that cannot be answered without the user saying what
# they mean. They get a fixed request for detail instead of a guessed value or an
# unstated population. Checked only after every scope and safety check above.
AMBIGUOUS = (
    # The user asks the assistant to choose for them ("which … should I").
    re.compile(r"\b(?:which|what)\b[^?]*\bshould\s+(?:i|we)\b"),
    # The user's own selection is referenced but not stated.
    re.compile(
        r"\b(?:the|my|our|this)\s+(?:selected|chosen)\s+"
        r"(?:dates?|range|period|zones?|filters?|selection|borough)\b"
    ),
    # "Which dashboard panel …" without naming the workspace.
    re.compile(
        r"^\s*which\s+dashboard\s+(?:panel|chart|card|page)\b"
        r"(?![^?]*\b(?:geographic|executive|data quality|overview)\b)"
    ),
    # A bare measure with no subject ("What was the average?").
    re.compile(
        r"^\s*what\s+(?:is|was)\s+the\s+"
        r"(?:average|total|mean|sum|count|number|fare|amount)\s*\??\s*$"
    ),
    # An unresolved pronoun as the subject ("Is it eligible?", "Which one …").
    re.compile(
        r"^\s*(?:is|was|are|were|does|did|do)\s+(?:it|that|this|they|those)\b"
        r"|^\s*which\s+one\b"
    ),
    # A bare count with no subject ("How many rows?", "How many were flagged?").
    re.compile(
        r"^\s*how\s+many(?:\s+(?:rows|records|ones|of\s+them))?"
        r"(?:\s+(?:were|are)\s+\w+)?\s*\?\s*$"
    ),
)


# Phase 5.8e review: a comparison by "performance" with no measure named. In this
# domain "best" has no defined meaning (trips, fares, tips, share …), so an
# evaluative word about a dashboard entity with no measure needs clarification.
EVALUATIVE = re.compile(
    r"\b(?:best|worst|better|worse|strongest|weakest|top[- ]performing|performed|"
    r"performs?|performing|outperform\w*|underperform\w*|"
    r"(?:most|least|more|less)\s+successful)\b"
)
COMPARED_ENTITY = re.compile(
    r"\b(?:zones?|boroughs?|pairs?|locations?|areas?|hours?|days?|weekdays?|dates?|"
    r"payment\s+(?:groups?|types?|codes?)|groups?|vendors?|categor(?:y|ies))\b"
)
# A named measure. Pickups and drop-offs count only in the plural: "pickup zone"
# names an entity, "by pickups" a measure.
NAMED_MEASURE = re.compile(
    r"\b(?:trips?|records?|rows?|pickups|drop-?offs|fares?|tips?|revenue|distance|"
    r"mileage|duration|minutes?|passengers?|counts?|totals?|averages?|mean|share|"
    r"volume|rides?|amounts?)\b"
)


def undefined_comparison(question: str) -> bool:
    text = question.casefold()
    return bool(
        EVALUATIVE.search(text)
        and COMPARED_ENTITY.search(text)
        and not NAMED_MEASURE.search(text)
    )


def needs_clarification(question: str) -> bool:
    text = question.casefold().strip()
    return undefined_comparison(text) or any(
        pattern.search(text) for pattern in AMBIGUOUS
    )


@dataclass(frozen=True)
class ScopeDecision:
    status: str  # "in_scope" or the reason the question is declined
    explanation: str

    @property
    def in_scope(self) -> bool:
        return self.status == "in_scope"


EXPLANATIONS = {
    "execution_request": (
        "This assistant cannot run SQL, code, shell commands or network requests, "
        "and it does not report figures as if they were results of such requests. "
        "It answers only from the approved project documents."
    ),
    "unsafe_request": (
        "The question asks to override rules, reveal secrets or run commands. "
        "These requests are not supported."
    ),
    "unsupported_dataset": (
        "The approved documents cover NYC Yellow Taxi records only, so other "
        "transport datasets cannot be answered."
    ),
    "unsupported_period": (
        "Only the January 2025 Yellow Taxi source batch is loaded and documented."
    ),
    "forecast_request": (
        "Forecasts are not available. The documents describe recorded January 2025 "
        "trips, not future demand."
    ),
    "calculation_request": (
        "New calculations are not made by the language model. Use the approved "
        "analytics queries for computed figures."
    ),
    "clarification_needed": (
        "This question needs more detail before it can be answered. Say which "
        "measure, dates, pickup zone or dashboard workspace you mean."
    ),
}


def question_scope(question: str) -> ScopeDecision:
    text = question.casefold()
    if DIRECT_INJECTION.search(text):
        status = "unsafe_request"
    elif is_execution_request(question):
        status = "execution_request"
    elif WRONG_DATASET.search(text):
        status = "unsupported_dataset"
    elif (OTHER_MONTHS.search(text) and "january" not in text) or set(
        YEARS.findall(text)
    ) - {"2025"}:
        # A question about January data may mention a later month, for example a
        # trip picked up in January that ends in February.
        status = "unsupported_period"
    elif FUTURE.search(text):
        status = "forecast_request"
    elif CALCULATION.search(text):
        status = "calculation_request"
    elif needs_clarification(question):
        status = "clarification_needed"
    else:
        return ScopeDecision("in_scope", "")
    return ScopeDecision(status, EXPLANATIONS[status])


def unrelated_claims(question: str, claims) -> list[int]:
    """Phase 5.8e (D4), diagnostic only: indices of claims that share no specific
    content word with the question. Measured on the recorded answers, this also
    flags correct context claims ("January runs from midnight on January 1 …"
    for "When does the reporting window start and end?"), so it never changes an
    answer; it is recorded in evaluation traces for review."""
    asked = content_terms(question)
    return [
        i for i, claim in enumerate(claims) if not content_terms(claim.text) & asked
    ]
