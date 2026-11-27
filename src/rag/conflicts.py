"""Semantic contradiction safeguards (Stage 5.7d, D4).

A small, reviewed, domain-specific lexicon of opposed meanings, used only to
**find** contradictions. It never shows that a claim is supported, and it never
substitutes one word for another anywhere else.

Two statements conflict through the lexicon when all of the following hold:

- their fields and months are compatible (``claim_checks.compatible``);
- they share at least two distinctive content words, not counting lexicon words
  or generic label words (an optional reviewed subject, such as a fact
  registry record's, counts as part of a statement);
- their qualifiers ("for …", "from …", "in …", "within …", "during …" after the
  opposed word) are compatible: both absent, or overlapping;
- when both name an object (the words after the opposed word), the objects
  share a distinctive term (Phase 5.8c, O1; not applied to every/only scope);
- an odd number of lexicon groups have opposite polarity in the two statements.
  Two flips agree ("Positive tips are counted" and "Non-positive tips are
  excluded" say the same thing), so an even number is not a conflict.

A negation before a lexicon word (within three words, same clause) inverts it.
A negated limiter ("not only") is ignored, as is a group a statement uses with
mixed polarity.
"""

import re
from dataclasses import dataclass

from src.rag.claim_checks import (
    FUNCTION_WORDS,
    GENERIC_LABEL_WORDS,
    PRONOUNS,
    QUANTIFIERS,
    SUBJECT_END,
    WORD,
    _stem5,
    compatible,
    contradicts,
    fold,
)


@dataclass(frozen=True)
class Group:
    name: str
    affirm: re.Pattern
    deny: re.Pattern


def _words(*forms: str) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(forms) + r")\b")


# Reviewed lexicon. Each pattern runs on folded text (see claim_checks.fold), so
# "non-positive" is the single word "nonpositive".
GROUPS = (
    Group(
        "keep",
        _words(
            r"keeps?",
            "kept",
            "keeping",
            r"preserve[sd]?",
            "preserving",
            r"retain(?:s|ed)?",
            r"remain(?:s|ed)?",
            # Phase 5.8b (A1, reviewed).
            r"restore[sd]?",
            r"recover(?:s|ed|able)?",
            r"stays?",
        ),
        _words(
            r"remove[sd]?",
            "removing",
            r"delete[sd]?",
            "deleting",
            r"drop(?:s|ped)?(?![-\w])",
            r"discard(?:s|ed)?",
        ),
    ),
    Group(
        "include",
        _words(r"include[sd]?", "including"),
        _words(r"exclude[sd]?", "excluding", r"omit(?:s|ted)?"),
    ),
    Group("present", _words("present"), _words("absent")),
    Group("eligible", _words("eligible", "valid"), _words("ineligible", "invalid")),
    Group("positive", _words("positive"), _words("nonpositive")),
    Group("negative", _words("negative"), _words("nonnegative")),
    Group(
        "zero_excluded",  # affirm: zero is not allowed; deny: zero is allowed
        _words(
            "greater than zero", "more than zero", "above zero", "strictly positive"
        ),
        _words(
            "zero allowed",
            "zero is allowed",
            r"zeros? (?:are|is) allowed",
            r"(?:keeps?|kept|allows?|allowed|accepts?|accepted) zero",
            "including zero",
            "zero or more",
            "zero and negative",
        ),
    ),
    Group("scope", _words("every", "all", "each"), _words("only")),
    # Phase 5.8b (A1, reviewed): what a page shows, and whether a value can change.
    Group("visibility", _words(r"reveals?", r"shows?"), _words(r"hides?", "hidden")),
    Group(
        "mutability",  # affirm: fixed; deny: changeable
        _words("fixed", "cannot be changed"),
        _words("can be changed", r"overwrites?"),
    ),
)
NEGATORS = frozenset(
    {
        "not",
        "never",
        "no",
        "cannot",
        "without",
        "isn't",
        "aren't",
        "doesn't",
        "don't",
        "wasn't",
        "weren't",
        "won't",
        "can't",
        "nor",
        "neither",
    }
)
SENTENCE_END = re.compile(r"[.;|\n]")
CLAUSE_END = re.compile(r"[,.;:()|!?]|\bbut\b|\bwhile\b|\bwhereas\b")
QUALIFIER = re.compile(r"\b(?:for|from|in|within|during)\b")
ARTICLES = frozenset({"the", "a", "an"})


def _stem(word: str) -> str:
    word = word[:-1] if len(word) > 3 and word.endswith("s") else word
    return _stem5(word)


def distinctive_terms(text: str) -> set[str]:
    """Content words that identify what a statement is about."""
    return {
        _stem(w)
        for w in WORD.findall(fold(text))
        if w not in FUNCTION_WORDS and len(w) > 2 and not w.isdigit()
    } - GENERIC_LABEL_WORDS


def _clause_subject(text: str, start: int) -> tuple[frozenset[str], bool]:
    """(subject nouns, pronoun subject) of the clause before a lexicon use.
    Phase 5.8c (C3): finite verbs and quantifiers are not subject nouns."""
    clause_start = 0
    for match in CLAUSE_END.finditer(text, 0, start):
        clause_start = match.end()
    words = WORD.findall(text[clause_start:start])
    nouns = (
        frozenset(
            _stem(w)
            for w in words
            if w not in FUNCTION_WORDS
            and w not in QUANTIFIERS
            and not SUBJECT_END.fullmatch(w)
            and len(w) > 2
            and not w.isdigit()
        )
        - GENERIC_LABEL_WORDS
    )
    return nouns, not nouns and bool(PRONOUNS & set(words))


def _negated(text: str, start: int) -> bool:
    clause_start = 0
    for match in CLAUSE_END.finditer(text, 0, start):
        clause_start = match.end()
    before = WORD.findall(text[clause_start:start])[-3:]
    return bool(NEGATORS & set(before))


def _universal_nouns(text: str, end: int) -> frozenset[str]:
    """The next three content words after a universal quantifier (Phase 5.8b, A2):
    "every Data Quality panel" ranges over a panel, not over "data"."""
    words = [
        w
        for w in WORD.findall(text[end:])
        if w not in ARTICLES and w not in FUNCTION_WORDS and not w.isdigit()
    ]
    return frozenset(_stem(w) for w in words[:3])


@dataclass(frozen=True)
class Use:
    polarity: int  # +1 affirm, -1 deny (after negation)
    end: int  # where the matched phrase ends, for qualifiers
    nouns: frozenset[str]  # content words after a universal quantifier
    sentence: str  # the sentence or table cell holding the use
    subject: frozenset[str] = frozenset()  # subject nouns before it in its clause
    pronoun: bool = False  # the clause's subject is a pronoun ("It preserves …")
    start: int = 0  # where the matched phrase starts


def _sentence(folded: str, start: int, end: int) -> str:
    left = 0
    for match in SENTENCE_END.finditer(folded, 0, start):
        left = match.end()
    right = SENTENCE_END.search(folded, end)
    return folded[left : right.start() if right else len(folded)]


def stances(text: str) -> dict[str, list[Use]]:
    """Every lexicon use in a statement, by group, with negation applied."""
    folded = fold(text)
    found: dict[str, list[Use]] = {}
    for group in GROUPS:
        for pattern, polarity in ((group.affirm, 1), (group.deny, -1)):
            for match in pattern.finditer(folded):
                negated = _negated(folded, match.start())
                sentence = _sentence(folded, match.start(), match.end())
                subject, pronoun = _clause_subject(folded, match.start())
                if group.name == "scope":
                    if negated:
                        continue  # "not only", "not every": no clear stance
                    nouns = (
                        _universal_nouns(folded, match.end())
                        if polarity == 1
                        else frozenset()
                    )
                    found.setdefault(group.name, []).append(
                        Use(
                            polarity,
                            match.end(),
                            nouns,
                            sentence,
                            subject,
                            pronoun,
                            match.start(),
                        )
                    )
                    continue
                found.setdefault(group.name, []).append(
                    Use(
                        -polarity if negated else polarity,
                        match.end(),
                        frozenset(),
                        sentence,
                        subject,
                        pronoun,
                        match.start(),
                    )
                )
    return found


def _polarity(uses: list[Use]) -> int | None:
    values = {u.polarity for u in uses}
    return values.pop() if len(values) == 1 else None


def _qualifier(text: str, end: int) -> set[str]:
    folded = fold(text)
    rest = folded[end:]
    stop = CLAUSE_END.search(rest)
    clause = rest[: stop.start()] if stop else rest
    match = QUALIFIER.search(clause)
    return distinctive_terms(clause[match.end() :]) if match else set()


# Before a passive participle ("is deleted"), or intransitive keep verbs ("remain
# in PostgreSQL"), the words that follow are not an object: the subject is.
PASSIVE = frozenset({"is", "are", "was", "were", "be", "been", "being"})
INTRANSITIVE = frozenset({"remain", "remains", "remained", "stay", "stays"})


def _object(text: str, start: int, end: int) -> set[str]:
    """Up to four content words after an active, transitive opposed word, within
    its clause: what is kept, shown or changed. Empty when the use is passive or
    intransitive ("is restored", "remain in PostgreSQL") or ends the clause."""
    folded = fold(text)
    if folded[start:end] in INTRANSITIVE:
        return set()
    before = WORD.findall(folded[:start])[-2:]
    if PASSIVE & set(before):
        return set()
    rest = folded[end:]
    stop = CLAUSE_END.search(rest)
    words = [
        w
        for w in WORD.findall(rest[: stop.start()] if stop else rest)
        if w not in FUNCTION_WORDS
        and w not in QUANTIFIERS
        and len(w) > 2
        and not w.isdigit()
    ]
    return {_stem(w) for w in words[:4]} - GENERIC_LABEL_WORDS


@dataclass(frozen=True)
class Opposition:
    groups: tuple[str, ...]


# Words the groups apply to; they identify a subject even inside a matched phrase.
OBJECT_WORDS = frozenset({"zero"})


def _group_words(group: Group, text: str) -> set[str]:
    """Stems of the group's own words used in the text (never its objects)."""
    folded = fold(text)
    words = set()
    for pattern in (group.affirm, group.deny):
        for match in pattern.finditer(folded):
            words |= {w for w in WORD.findall(match.group()) if w not in OBJECT_WORDS}
    return {_stem(w) for w in words}


def _related(
    group: Group,
    ua: Use,
    ub: Use,
    first_subject: str,
    second_subject: str,
    cited: bool = False,
) -> bool:
    """The two uses talk about the same thing: compatible fields and months, and
    at least two shared distinctive words within their sentences (plus any
    reviewed subject), not counting the opposed group's own words."""
    a, b = ua.sentence + " " + first_subject, ub.sentence + " " + second_subject
    if not compatible(a, b):
        return False
    shared = (distinctive_terms(a) - _group_words(group, a)) & (
        distinctive_terms(b) - _group_words(group, b)
    )
    if len(shared) < 2:
        return False
    if cited:
        return True  # Phase 5.8d: a claim and its own cited quote share a topic
    # Phase 5.8c (C4): when both uses have an explicit subject, the subjects
    # must overlap. A pronoun subject ("It preserves …") leaves only the
    # shared-words rule. A clause with no subject at all (it opens with a
    # quantifier, or is a verbless list item) gives no opposition.
    sa = ua.subject | distinctive_terms(first_subject)
    sb = ub.subject | distinctive_terms(second_subject)
    if sa and sb:
        return bool(sa & sb)
    return (bool(sa) or ua.pronoun) and (bool(sb) or ub.pronoun)


def opposition(
    first: str,
    second: str,
    first_subject: str = "",
    second_subject: str = "",
    cited: bool = False,
) -> Opposition | None:
    """The opposed groups when the two statements conflict through the lexicon.

    ``cited`` (Phase 5.8d) marks a claim compared with the quote it cites as its
    own support. The citation already asserts that both are about the same
    thing, so the subject-overlap (C4) and qualifier checks are skipped; field
    and month compatibility, shared terms, object overlap and the odd-flip rule
    still apply. It only ever adds rejections.
    """
    a, b = stances(first), stances(second)
    opposed = []
    groups = {g.name: g for g in GROUPS}
    for name in sorted(a.keys() & b.keys()):
        group = groups[name]
        pa, pb = _polarity(a[name]), _polarity(b[name])
        if pa is None or pb is None or pa == pb:
            continue
        found = False
        for ua in a[name]:
            for ub in b[name]:
                if not _related(group, ua, ub, first_subject, second_subject, cited):
                    continue
                if name == "scope":
                    # The universal quantifier must range over something the
                    # other statement names.
                    universal, other = (ua, ub) if ua.polarity == 1 else (ub, ua)
                    other_terms = {_stem(w) for w in WORD.findall(other.sentence)}
                    if not universal.nouns & other_terms:
                        continue
                qa, qb = _qualifier(first, ua.end), _qualifier(second, ub.end)
                if not cited and (qa or qb) and not qa & qb:
                    continue  # different scopes ("for trip volume" against none)
                if name != "scope":
                    # Phase 5.8c (O1): when both name what is kept, shown or
                    # changed, it must be the same thing ("shows a badge" does
                    # not oppose "hides the drop-off analysis").
                    oa = _object(first, ua.start, ua.end)
                    ob = _object(second, ub.start, ub.end)
                    if oa and ob and not oa & ob:
                        continue
                found = True
        if found:
            opposed.append(name)
    if len(opposed) % 2 == 1:
        return Opposition(tuple(opposed))
    return None


def opposes(
    first: str, second: str, first_subject: str = "", second_subject: str = ""
) -> bool:
    return opposition(first, second, first_subject, second_subject) is not None


def conflicting(first: str, second: str) -> bool:
    """Negation-based (Stage 5.6/5.7c) or lexicon-based (5.7d) contradiction."""
    return contradicts(first, second) or opposes(first, second)
