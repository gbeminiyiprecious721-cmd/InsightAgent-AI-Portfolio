"""Deterministic claim checks added in Stage 5.6.

Each function compares a claim with the exact quote it cites and the source line
holding that quote. They are transparent rules, not semantic understanding:

- numbers: a claim's number must equal a quoted number, or be that number
  correctly rounded or scaled ("about 1.31" for 1.30885, "$59.4 million"), and keep
  its unit (minutes are not hours);
- negation scope: a negation in the source must be carried by the claim with an
  overlapping scope ("totals rather than daily averages" for "totals, not averages
  per day"), and a claim must not negate what the source affirms or affirm what it
  negates ("averages rather than totals");
- overreach: universal quantifiers, causes, comparisons and added restrictions the
  source line does not state are rejected ("every month", "because", "larger than");
- field identity: a claim about one data field or quality category cannot cite a
  table row about another (the passenger KPI cannot borrow the distance rule);
- completeness: a claim that drops a limiter such as "only" or a condition is kept
  but marked incomplete;
- conflicts: claims are compared with each other and with every supplied passage,
  by negation scope and by figures stated for the same metric.

They reduce, but cannot eliminate, wrong claims that reuse their quote's words.
"""

import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

WORD = re.compile(r"[a-z0-9_]+(?:'[a-z]+)?")
CLAUSE_BREAK = re.compile(r"[,.;:()|!?]|\bbut\b|\band\b|\bwhile\b|\bwhereas\b")

# Grammatical words ignored when comparing scopes and subjects.
_FUNCTION_TEXT = (
    "a an the of to in on for by with at from as is are was were be been being it its "
    "this that these those there their they them which who whom whose and or but if "
    "than then so such per can may might must should would could will do does did has "
    "have had into onto over under up down out about also any each"
)
FUNCTION_WORDS = frozenset(_FUNCTION_TEXT.split())

# --- Numbers and units --------------------------------------------------------------

NUMBER = re.compile(
    r"(?P<dollar>\$\s?)?(?P<value>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<scale>thousand|million|billion|bn|m\b|k\b)?\s*(?P<unit>%|percent\b|[a-z]+)?",
    re.IGNORECASE,
)
SCALES = {"thousand": 3, "k": 3, "million": 6, "m": 6, "billion": 9, "bn": 9}
UNITS = {
    "%": "%",
    "percent": "%",
    "min": "minute",
    "mins": "minute",
    "minute": "minute",
    "minutes": "minute",
    "hour": "hour",
    "hours": "hour",
    "hr": "hour",
    "hrs": "hour",
    "second": "second",
    "seconds": "second",
    "mile": "mile",
    "miles": "mile",
    "mi": "mile",
    "km": "km",
    "kilometre": "km",
    "kilometres": "km",
    "kilometer": "km",
    "kilometers": "km",
    "day": "day",
    "days": "day",
}
PERIOD_VALUES = frozenset({Decimal(2025)})


def _numbers(text: str) -> list[tuple[Decimal, int, str | None]]:
    """(value, decimal places of the written figure, unit) for each number."""
    found = []
    for match in NUMBER.finditer(text):
        raw = match.group("value").replace(",", "")
        try:
            value = Decimal(raw)
        except InvalidOperation:
            continue
        places = len(raw.split(".")[1]) if "." in raw else 0
        scale = (match.group("scale") or "").lower()
        if scale in SCALES:
            value = value.scaleb(SCALES[scale])
            places -= SCALES[scale]
        unit = (
            "$"
            if match.group("dollar")
            else UNITS.get((match.group("unit") or "").lower())
        )
        found.append((value, places, unit))
    return found


def _rounds_to(source: Decimal, claimed: Decimal, places: int) -> bool:
    step = Decimal(1).scaleb(-places)
    return source.quantize(step, rounding=ROUND_HALF_UP) == claimed


_MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|"
    r"november|december)"
)
DATE_DAYS = re.compile(
    rf"\b(\d{{1,2}})(?:\s*(?:-|–|to|and|until)\s*(\d{{1,2}}))?\s+{_MONTH}\b"
    rf"|\b{_MONTH}\s+(\d{{1,2}})(?:\s*(?:-|–|to|and|until)\s*(\d{{1,2}}))?\b",
    re.IGNORECASE,
)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def _scope_numbers(claim: str, question: str) -> set[Decimal]:
    """Day numbers in the claim's date expressions, and years, that the question
    also states. They describe what was asked, never a measured figure."""
    if not question:
        return set()
    in_claim = {
        Decimal(d) for m in DATE_DAYS.finditer(claim) for d in m.groups() if d
    } | {Decimal(y) for y in YEAR.findall(claim)}
    in_question = {v for v, _, _ in _numbers(question)}
    return in_claim & in_question


# Phase 5.8d: unit words by dimension, compared even without a number nearby
# ("metres per eligible record" for "miles per eligible record").
UNIT_DIMENSIONS = {
    "currency": {
        "$": "usd",
        "usd": "usd",
        "dollar": "usd",
        "dollars": "usd",
        "cent": "cent",
        "cents": "cent",
    },
    "length": {
        "mile": "mile",
        "miles": "mile",
        "metre": "metre",
        "metres": "metre",
        "meter": "metre",
        "meters": "metre",
        "kilometre": "km",
        "kilometres": "km",
        "kilometer": "km",
        "kilometers": "km",
        "km": "km",
        "feet": "foot",
        "foot": "foot",
    },
}
UNIT_TOKEN = re.compile(r"\$|[a-z]+")


def unit_word_problem(claim: str, source: str) -> str | None:
    """unit_mismatch when the claim and its source both name a unit of one
    dimension (currency, length) and share none."""
    claim_tokens = UNIT_TOKEN.findall(claim.casefold())
    source_tokens = UNIT_TOKEN.findall(source.casefold())
    for words in UNIT_DIMENSIONS.values():
        claimed = {words[w] for w in claim_tokens if w in words}
        stated = {words[w] for w in source_tokens if w in words}
        if claimed and stated and not claimed & stated:
            return "unit_mismatch"
    return None


def number_problem(claim: str, source: str, question: str = "") -> str | None:
    """unsupported_number or unit_mismatch, or None when every number is supported.

    A claimed number must equal a source number, or equal it correctly rounded to
    the claim's precision. A unit written next to both numbers must agree.
    Stage 5.7c: day numbers inside a date expression, and years, may come from
    the question (they state the asked period); all other figures must come from
    the source.
    """
    quoted = _numbers(source)
    scope = _scope_numbers(claim, question)
    for value, places, unit in _numbers(claim):
        if value in PERIOD_VALUES or value in scope:
            continue
        matches = [
            q_unit
            for q_value, _, q_unit in quoted
            if q_value == value or _rounds_to(q_value, value, places)
        ]
        if not matches:
            return "unsupported_number"
        if unit and unit != "$" and all(u and u != unit for u in matches):
            return "unit_mismatch"
    return None


# --- Negation scope -------------------------------------------------------------------

# Cues that negate or exclude what follows them.
NEGATION_CUES = re.compile(
    r"\b(not|never|no|none|neither|nor|without|cannot|can't|isn't|aren't|doesn't|"
    r"don't|won't|wasn't|weren't|omits?|omitted|excludes?|excluded|excluding|"
    r"rather than|instead of|other than|leaves out|leave out|left out|"
    r"distinct from|different from|separate from|apart from)\b"
)
# Determiner uses of "no" that do not negate a statement ("no-charge" codes).
NO_DETERMINER = re.compile(r"\bno[- ](charge|show)\b")


# Stage 5.7d (D1): a negating prefix joins its word ("non-positive" -> "nonpositive"),
# so a prefix-negated term is never read as the plain term it negates.
PREFIX_NEGATION = re.compile(r"\bnon[- ](?=[a-z])")


def fold(text: str) -> str:
    """Casefold and join prefix negations; the one text normalisation for terms."""
    return PREFIX_NEGATION.sub("non", text.casefold())


def _stem5(word: str) -> str:
    return word[:5]


def _terms(text: str) -> set[str]:
    return {
        _stem5(w)
        for w in WORD.findall(fold(text))
        if w not in FUNCTION_WORDS and len(w) > 2 and not w.isdigit()
    }


def negated_scopes(text: str) -> list[set[str]]:
    """Content-word scopes following each negation cue, up to the clause end."""
    lowered = NO_DETERMINER.sub(" ", fold(text))
    scopes = []
    for cue in NEGATION_CUES.finditer(lowered):
        rest = lowered[cue.end() :]
        stop = CLAUSE_BREAK.search(rest)
        clause = rest[: stop.start()] if stop else rest
        words = [
            _stem5(w)
            for w in WORD.findall(clause)
            if w not in FUNCTION_WORDS and len(w) > 2 and not w.isdigit()
        ][:4]
        scopes.append(set(words))
    return scopes


def negated_scope_lists(text: str) -> list[list[str]]:
    """Like negated_scopes, but ordered, so the negated predicate comes first."""
    lowered = NO_DETERMINER.sub(" ", fold(text))
    scopes = []
    for cue in NEGATION_CUES.finditer(lowered):
        rest = lowered[cue.end() :]
        stop = CLAUSE_BREAK.search(rest)
        clause = rest[: stop.start()] if stop else rest
        words = [
            _stem5(w)
            for w in WORD.findall(clause)
            if w not in FUNCTION_WORDS and len(w) > 2 and not w.isdigit()
        ][:4]
        if words:
            scopes.append(words)
    return scopes


def _first_scope_word(words: list[str]) -> str:
    return words[0]


# Phase 5.8d (B3, reviewed): exact polarity equivalences.
INTACT = re.compile(
    r"\b(?:leaves?|leaving|keeps?|keeping)\s+((?:[\w-]+\s+){0,2}?[\w-]+)\s+"
    r"(?:intact|unchanged|unaffected)\b"
)
QUALITY_CATEGORIES = ("incomplete", "suspicious")


def _follows(text: str, label: str, figure: str) -> bool:
    """True when ``figure`` (digits only) is the first number after ``label``."""
    match = re.search(rf"\b{re.escape(label)}\b\s*([\d,]+)", text)
    return bool(match) and match.group(1).replace(",", "") == figure


def _claim_negations(claim: str, source_line: str) -> list[list[str]]:
    """The claim's negated scopes (first word first), with three reviewed
    equivalences applied (Phase 5.8d, B3):

    - "no X" / "without X" is not a negation when the source says "NULL X";
    - "leaves X intact / unchanged / unaffected" negates a change to X;
    - "A but not B" is not a negation of B when A and B are the exclusive
      quality categories and every figure in the claim directly follows
      "A only" in the source ("suspicious only 118,712").
    """
    claim_folded, line = fold(claim), fold(source_line)
    nulls = {_stem5(w) for w in re.findall(r"\bnull\s+([a-z]+)", line)}
    figures = [value.replace(",", "") for value in re.findall(r"\d[\d,]*", claim)]
    exclusive = {
        _stem5(b)
        for a, b in re.findall(r"\b([a-z]+)\s+but\s+not\s+([a-z]+)", claim_folded)
        if {a, b} <= set(QUALITY_CATEGORIES)
        and figures
        and all(_follows(line, f"{a} only", figure) for figure in figures)
    }
    scopes = []
    lowered = NO_DETERMINER.sub(" ", claim_folded)
    for cue in NEGATION_CUES.finditer(lowered):
        rest = lowered[cue.end() :]
        stop = CLAUSE_BREAK.search(rest)
        clause = rest[: stop.start()] if stop else rest
        words = [
            _stem5(w)
            for w in WORD.findall(clause)
            if w not in FUNCTION_WORDS and len(w) > 2 and not w.isdigit()
        ][:4]
        if not words:
            scopes.append(words)  # as before: a negation, with no scope words
            continue
        if cue.group() in ("no", "without") and words[0] in nulls:
            continue
        if words[0] in exclusive:
            continue
        scopes.append(words)
    for match in INTACT.finditer(claim_folded):
        words = [
            _stem5(w)
            for w in WORD.findall(match.group(1))
            if w not in FUNCTION_WORDS and len(w) > 2
        ]
        if words:
            scopes.append(words)
    return scopes


def polarity_problem(claim: str, source_line: str) -> str | None:
    """polarity_mismatch when the claim drops, inverts or adds a negation."""
    source_scopes = [s for s in negated_scopes(source_line) if s]
    claim_lists = _claim_negations(claim, source_line)
    claim_scopes = [set(words) for words in claim_lists]
    source_negated = set().union(*source_scopes) if source_scopes else set()
    source_affirmed = _terms(NEGATION_CUES.sub(" ", fold(source_line))) - (
        source_negated
    )
    claim_negated = set().union(*claim_scopes) if claim_scopes else set()
    claim_terms = _terms(claim)
    # 1. The source negates something the claim talks about: the claim must also
    #    negate it.
    relevant = [s for s in source_scopes if s & claim_terms]
    if relevant and not claim_scopes:
        return "polarity_mismatch"
    # 2. The claim negates something else, typically what the source affirms
    #    ("averages rather than totals" for "totals, not averages").
    inverted = claim_negated and not claim_negated & source_negated
    if relevant and inverted and claim_negated & source_affirmed:
        return "polarity_mismatch"
    # 3. The claim negates the very predicate an un-negated source affirms
    #    ("not preserved" for "preserved"). Only the first word after each negation
    #    counts, so "does not change every panel" is not read as denying "panel".
    predicates = {_first_scope_word(words) for words in claim_lists if words}
    if not source_scopes and predicates & source_affirmed:
        return "polarity_mismatch"
    return None


# --- Overreach ----------------------------------------------------------------------

UNIVERSAL = re.compile(
    r"\b(every|always|all|throughout|each (month|year|day|week)|any time|anytime|"
    r"forever|in general|universally)\b"
)
CAUSAL = re.compile(
    r"\b(because|since|due to|so that|therefore|thus|hence|as a result|which means|"
    r"in order to|caused by|leads to|results in)\b"
)
COMPARATIVE = re.compile(
    r"\b(more|fewer|less|larger|smaller|greater|higher|lower|bigger|exceeds?|"
    r"exceeded|outnumber\w*)\b\s+(\w+\s+){0,4}?than\b|\b(exceeds?|exceeded|"
    r"outnumber\w*)\b"
)
LIMITERS = re.compile(r"\b(only|solely|exclusively)\b")
SOURCE_LIMITS = re.compile(r"\b(only|require[sd]?|must|except|unless|solely)\b")
MONTH_WORDS = re.compile(
    r"\b(january|february|march|april|june|july|august|september|october|"
    r"november|december)\b"
)
# "May" is a month only in a date context; otherwise it is the modal verb ("may
# include negative fares"). Case matters: the modal is lower case mid-sentence.
_DATE_PREPOSITION = re.compile(
    r"\b(?:in|during|of|from|to|until|through|since|by|before|after|early|late|"
    r"mid-?)\s+$",
    re.IGNORECASE,
)
_DAY_OR_YEAR_AFTER = re.compile(r"^\s+(?:\d{1,2}(?:st|nd|rd|th)?|(?:19|20)\d{2})\b")
_DAY_BEFORE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+$")


def months_in(text: str) -> set[str]:
    """Calendar months a text refers to (Stage 5.7c: the modal "may" is excluded).

    Each "may" is judged by its context. It is the month when a day or year
    follows ("may 2025", "May 1"), when a day precedes it ("1 May"), or when it
    is written "May" after a date preposition ("in May"). Otherwise it is the
    modal verb ("may include negative fares").
    """
    found = set(MONTH_WORDS.findall(text.casefold()))
    for match in re.finditer(r"\bmay\b", text, re.IGNORECASE):
        before, after = text[: match.start()], text[match.end() :]
        if (
            _DAY_OR_YEAR_AFTER.match(after)
            or _DAY_BEFORE.search(before)
            or (match.group() == "May" and _DATE_PREPOSITION.search(before))
        ):
            found.add("may")
            break
    return found


def _negated_before(text: str, start: int) -> bool:
    before = WORD.findall(text[:start])[-3:]
    return bool({"not", "no", "never", "doesn't", "isn't"} & set(before))


# Prepositions that make "all"/"every" a scope phrase ("across all payment
# groups") rather than a universal claim ("All records are eligible").
SCOPE_PREPOSITION = re.compile(
    r"\b(?:across|for|in|of|over|within|from)\s+(all|every)\s+(\w+)(?:\s+(\w+))?"
)
# ", as <clause with a verb>" introduces a reason ("…, as the control changes …").
AS_CLAUSE = re.compile(
    r",\s+as\s+(?:\w+\s+){0,6}?(?:is|are|was|were|has|have|changes?|requires?|"
    r"keeps?|omits?|includes?|excludes?|uses?|applies|can|cannot|does|do|counts?|"
    r"remains?|describes?|measures?)\b"
)


def _question_scope_phrase(text: str, start: int, question: str) -> bool:
    """True when "all/every" at ``start`` is a scope phrase the question uses."""
    for match in SCOPE_PREPOSITION.finditer(text):
        if match.start(1) == start:
            words = [w for w in match.groups()[1:] if w]
            phrase = f"{match.group(1)} {' '.join(words)}"
            short = f"{match.group(1)} {words[0]}"
            q = question.casefold()
            return phrase in q or short in q
    return False


def causal_split(claim: str) -> tuple[str, str] | None:
    """(effect, reason) when the claim states a reason, else None."""
    match = CAUSAL.search(claim.casefold()) or AS_CLAUSE.search(claim.casefold())
    if not match:
        return None
    if match.re is AS_CLAUSE:
        return claim[: match.start()], claim[match.start() + 1 :].strip()[3:]
    return claim[: match.start()], claim[match.end() :]


def effect_in_line(effect: str, source_line: str) -> bool:
    """True when at least half of the effect's distinctive words are in the line:
    a reason may only explain something the cited source actually discusses."""
    terms = _terms(effect) - GENERIC_LABEL_WORDS
    if not terms:
        return False
    return len(terms & _terms(source_line)) / len(terms) >= 0.5


def overreach_problem(
    claim: str,
    source_line: str,
    question: str = "",
    allow_causal: bool = False,
) -> str | None:
    """A universal, causal, comparative or restrictive claim the line does not make.

    Stage 5.6 allowed months named in the question. Stage 5.7c also allows a
    scope phrase with "all"/"every" taken from the question ("across all
    payment groups"), but never a universal subject ("All records are…").
    ``allow_causal`` is set by check_support once a stated reason has been
    verified on its own (see causal_split).
    """
    text, line = claim.casefold(), source_line.casefold()
    for match in UNIVERSAL.finditer(text):
        if match.group(1) in line or _negated_before(text, match.start()):
            continue
        if match.group(1) in ("all", "every") and _question_scope_phrase(
            text, match.start(), question
        ):
            continue
        return "unsupported_generalisation"
    causal = CAUSAL.search(text) or AS_CLAUSE.search(text)
    if causal and not CAUSAL.search(line) and not allow_causal:
        return "unsupported_causal"
    if COMPARATIVE.search(text) and not COMPARATIVE.search(line):
        return "unsupported_comparison"
    if LIMITERS.search(text) and not SOURCE_LIMITS.search(line):
        return "unsupported_restriction"
    months = (
        months_in(claim) - {"january"} - months_in(source_line) - months_in(question)
    )
    if months:
        return "time_scope_mismatch"
    return None


# --- Field and category identity ----------------------------------------------------

FIELDS = {
    "passenger": "passenger",
    "passengers": "passenger",
    "distance": "distance",
    "mileage": "distance",
    "duration": "duration",
    "fare": "fare",
    "fares": "fare",
    "tip": "tip",
    "tips": "tip",
    "volume": "volume",
}
CATEGORIES = ("incomplete", "suspicious", "valid", "ineligible")


def row_label(line: str) -> str:
    """The first cell of a Markdown table row, or '' for other lines."""
    stripped = line.strip()
    if not stripped.startswith("|"):
        return ""
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return cells[0].casefold() if cells else ""


def _fields(text: str) -> list[str]:
    return [
        FIELDS[w]
        for w in WORD.findall(text.casefold().replace("_", " "))
        if w in FIELDS
    ]


def field_problem(claim: str, quote: str, source_line: str) -> str | None:
    """subject_mismatch when a claim borrows another field's or category's row."""
    label = row_label(source_line)
    if not label:
        return None
    label_fields = set(_fields(label))
    claim_fields = _fields(claim)
    if label_fields and claim_fields:
        subject = claim_fields[0]
        if subject not in label_fields and subject not in _fields(quote):
            return "subject_mismatch"
    label_categories = {c for c in CATEGORIES if c in label}
    claim_categories = {
        c for c in CATEGORIES if re.search(rf"\b{c}\b", claim.casefold())
    }
    if (
        label_categories
        and claim_categories
        and not claim_categories & label_categories
    ):
        return "subject_mismatch"
    return None


# Verbs that end a claim's subject phrase ("The average passenger count | is ...").
SUBJECT_END = re.compile(
    r"\b(is|are|was|were|uses?|used|requires?|required|remains?|can|cannot|has|"
    r"have|had|includes?|included|measures?|describes?|counts?|applies|apply|keeps?|"
    r"kept|excludes?|stays?|does|do|must|may|means?|gives?|shows?|covers?|returns?)\b"
)
# Words too common in row labels to identify a metric.
GENERIC_LABEL_WORDS = frozenset({"count", "total", "numbe", "value", "janua", "2025"})
RULE_ATTRIBUTION = re.compile(
    r"\b(flag|eligib\w*|requires?|required|based on|uses?|used for|applies to)\b"
)
DEFINITION = re.compile(
    r"\b(is defined as|are defined as|means|refers? to|is the definition)\b"
)
# Source wording that defines something ("TLC defines code 2 as cash").
SOURCE_DEFINITION = re.compile(r"\b(defin\w*|means|refers? to|describes?)\b")


def _label_terms(label: str) -> set[str]:
    words = re.split(r"[^a-z0-9]+", label.casefold())
    return {_stem5(w) for w in words if len(w) > 2 and w not in FUNCTION_WORDS}


def row_subject_problem(claim: str, source_line: str) -> str | None:
    """subject_mismatch when a claim citing a table row is about another metric.

    The claim's subject (the words before its first verb) must share a distinctive
    word with the row label: "The average passenger count is ..." cannot cite the
    "Recorded trip count" row.
    """
    label = row_label(source_line)
    lowered = claim.casefold()
    # Only claims attributing a rule or flag to a metric: side facts that merely
    # restate a row's text ("A NULL ID forms its own group") are left to coverage.
    if not label or not RULE_ATTRIBUTION.search(lowered):
        return None
    end = SUBJECT_END.search(lowered)
    subject = lowered[: end.start()] if end else lowered
    subject_terms = _terms(subject) - GENERIC_LABEL_WORDS
    label_terms = _label_terms(label) - GENERIC_LABEL_WORDS
    if subject_terms and label_terms and not subject_terms & label_terms:
        return "subject_mismatch"
    return None


def definition_problem(claim: str, source_line: str) -> str | None:
    """A claim that defines something must cite text that defines it."""
    if DEFINITION.search(claim.casefold()) and not SOURCE_DEFINITION.search(
        source_line.casefold()
    ):
        return "unsupported_definition"
    return None


# --- Completeness ---------------------------------------------------------------------

CONDITIONS = re.compile(
    r"\b(only|except|unless|when|if|provided|excluding|at least|at most|strictly)\b"
)


def is_complete(claim: str, quote: str) -> bool:
    """False when the quote's limiter or condition is missing from the claim."""
    needed = {m.group(1) for m in CONDITIONS.finditer(quote.casefold())}
    present = {m.group(1) for m in CONDITIONS.finditer(claim.casefold())}
    return needed <= present


# --- Conflicts --------------------------------------------------------------------------


def statements(text: str) -> list[str]:
    """Sentences and table rows of a passage."""
    parts = []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            parts.append(line)
        else:
            parts.extend(s for s in re.split(r"(?<=[.!?])\s+", line) if s.strip())
    return [p for p in parts if _terms(p)]


# Phase 5.8c (C1-C3): words that never identify what a statement is about.
QUANTIFIERS = frozenset({"all", "every", "each", "only", "any", "some", "both"})
PRONOUNS = frozenset(
    {"it", "its", "this", "that", "these", "those", "they", "them", "which", "who"}
)
LIST_ITEM_BREAK = re.compile(r"[,;:()|]")


def _subject_nouns(text: str) -> set[str]:
    """Stems of the words that can name a subject: no function words, finite
    verbs (SUBJECT_END), quantifiers, numbers or generic label words (C3)."""
    return {
        _stem5(w)
        for w in WORD.findall(text)
        if w not in FUNCTION_WORDS
        and w not in QUANTIFIERS
        and not SUBJECT_END.fullmatch(w)
        and len(w) > 2
        and not w.isdigit()
    } - GENERIC_LABEL_WORDS


def _modifier_negation(lowered: str, cue: re.Match) -> bool:
    """C1: a negation inside a noun phrase ("a month with no batch", "rows
    without a pickup") or a verbless list item opened by the determiner "no"
    ("…, no focus zone, …") describes a thing; it does not deny a predicate.
    A contrastive ", not X" or ", never X" still denies one."""
    if cue.group() == "without":
        return True
    before = WORD.findall(lowered[: cue.start()])[-1:]
    if cue.group() != "no":
        return False  # ", not X" and ", never X" deny a predicate
    if before == ["with"]:
        return True
    left = 0
    for match in LIST_ITEM_BREAK.finditer(lowered, 0, cue.start()):
        left = match.end()
    right = LIST_ITEM_BREAK.search(lowered, cue.end())
    item = lowered[left : right.start() if right else len(lowered)]
    starts_with_cue = not lowered[left : cue.start()].strip()
    return starts_with_cue and not SUBJECT_END.search(item)


# Negation cues that compare two things; the compared thing follows the verb.
COMPARISON_CUES = frozenset(
    {
        "distinct from",
        "different from",
        "separate from",
        "apart from",
        "rather than",
        "instead of",
        "other than",
    }
)


def _negations_with_subject(text: str) -> list[tuple[set[str], list[str], bool]]:
    """(subject nouns, ordered negated scope, pronoun subject) per predicate
    negation. The subject nouns are the nouns before the sentence's finite verb
    (Phase 5.8h); for a comparison cue, or without a verb, the nouns before the
    cue."""
    lowered = NO_DETERMINER.sub(" ", fold(text))
    result = []
    for cue in NEGATION_CUES.finditer(lowered):
        if _modifier_negation(lowered, cue):
            continue
        sentence_start = (
            max(lowered.rfind(".", 0, cue.start()), lowered.rfind(";", 0, cue.start()))
            + 1
        )
        before = lowered[sentence_start : cue.start()]
        # Phase 5.8h (P2): the subject is the phrase before the finite verb, not
        # every word before the cue ("EWR, Unknown and N/A are lookup values, not
        # NYC boroughs" is about EWR, Unknown and N/A, not about "lookup values").
        # A comparison cue ("distinct from") compares the words after the verb, so
        # it keeps the words before the cue.
        verb = None if cue.group() in COMPARISON_CUES else _finite_verb(before)
        head = before[: verb.start()] if verb else before
        subject = _subject_nouns(head)
        pronoun = not subject and bool(PRONOUNS & set(WORD.findall(head)))
        rest = lowered[cue.end() :]
        stop = CLAUSE_BREAK.search(rest)
        clause = rest[: stop.start()] if stop else rest
        scope = [
            _stem5(w)
            for w in WORD.findall(clause)
            if w not in FUNCTION_WORDS and len(w) > 2 and not w.isdigit()
        ][:4]
        if scope:
            result.append((subject, scope, pronoun))
    return result


# A verb-like word straight after a determiner is a noun ("their counts").
DETERMINERS = frozenset(
    {"the", "a", "an", "its", "their", "this", "that", "these", "those", "our", "your"}
)


def _finite_verb(clause: str) -> re.Match | None:
    """The first SUBJECT_END word used as a verb, not as a noun (C2).

    Phase 5.8h (P2): the "a" of a slash term such as "N/A" is not an article,
    so "N/A are" keeps "are" as the verb.
    """
    for match in SUBJECT_END.finditer(clause):
        prefix = clause[: match.start()].rstrip()
        before = WORD.findall(prefix)[-1:]
        article = before and before[0] in DETERMINERS
        if not article or prefix.endswith("/" + before[0]):
            return match
    return None


def _affirmations(text: str) -> list[tuple[set[str], set[str]]]:
    """(subject nouns, predicate terms) per clause (C2): what each clause says
    about its subject, from its first finite verb on. A verbless clause
    has no known subject, and all its words count as its predicate."""
    lowered = fold(text)
    found = []
    for clause in CLAUSE_BREAK.split(lowered):
        verb = _finite_verb(clause)
        if verb:
            found.append(
                (_subject_nouns(clause[: verb.start()]), _terms(clause[verb.start() :]))
            )
        else:
            found.append((set(), _terms(clause)))
    return found


def compatible(first: str, second: str) -> bool:
    """Stage 5.7c: statements about different fields or months never conflict."""
    fa, fb = set(_fields(first)), set(_fields(second))
    if fa and fb and not fa & fb:
        return False
    ma, mb = months_in(first), months_in(second)
    return not (ma and mb and not ma & mb)


def contradicts(first: str, second: str) -> bool:
    """True when one statement negates what the other affirms about one subject.

    Both must share at least two content words. The negated scope of one (up to
    three words) must be fully affirmed in the other, which must not negate it.
    Stage 5.7c: fields and months must be compatible, so unrelated metrics are
    never compared. Phase 5.8c: negations inside noun phrases or verbless list
    items are ignored (C1); the negated core must be asserted in a clause's
    predicate, after its finite verb (C2); and that clause's subject nouns must
    overlap the negated statement's (C3). A pronoun subject needs at least three
    shared distinctive terms; a negation with no subject at all never counts.
    """
    a_terms, b_terms = _terms(first), _terms(second)
    if len(a_terms & b_terms) < 2 or not compatible(first, second):
        return False
    shared = len(a_terms & b_terms)
    for negating, other, other_terms in (
        (first, second, b_terms),
        (second, first, a_terms),
    ):
        scopes = negated_scopes(other)
        other_negated = set().union(*scopes) if scopes else set()
        clauses = _affirmations(other)
        for subject, scope, pronoun in _negations_with_subject(negating):
            core = set(scope[:3])
            if not core or core & other_negated:
                continue
            for other_subject, predicate in clauses:
                # C2: the negated core must be what the other clause asserts
                # about its subject, not merely mentioned anywhere in it.
                if not core <= predicate:
                    continue
                # C3: subject nouns must overlap. A pronoun subject falls back to
                # at least three shared distinctive terms; a clause without an
                # explicit subject (a verbless cell) keeps the Stage 5.7c rule,
                # the subject appearing outside the core; no subject at all is
                # never enough.
                if not subject:
                    if pronoun and shared >= 3:
                        return True
                elif other_subject:
                    if subject & other_subject:
                        return True
                elif subject & (other_terms - core):
                    return True
    return False


def _metric_key(row: str) -> tuple[str, int] | None:
    label = row_label(row)
    cells = row.strip().strip("|").split("|")
    if not label or len(cells) < 2 or not _numbers(" ".join(cells[1:])):
        return None
    return label, len(cells)


def figure_conflict(first: str, second: str) -> bool:
    """True when two table rows give different figures for the same metric label."""
    a, b = _metric_key(first), _metric_key(second)
    if not a or a != b:
        return False
    a_values = [v for v, _, _ in _numbers(first.split("|", 2)[-1])]
    b_values = [v for v, _, _ in _numbers(second.split("|", 2)[-1])]
    return a_values != b_values
