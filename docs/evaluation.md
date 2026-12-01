# Ask AI evaluation

This page records how the Ask AI assistant was tested, what happened, and what the tests do not show. The tests ran in the private development build against its four-document approved corpus (30 passages) with a local `qwen3:8b` model and `nomic-embed-text` embeddings. This repository contains neither that corpus nor the model, so **none of these results can be reproduced from this snapshot**.

## Summary

- **Three small live trials on 30 November 2026** used development questions. No unsupported claim was shown as verified in any of them. Complete correct answers rose from none (trial 1) to four of six (trial 3) after fixes between trials. Trial 3 missed its target of five of six.
- **A held-out test of the claim checks, run once on 24 November 2026, failed 8 of its 14 gates.** The deterministic support check accepted 7 of 16 contradicting claims and 1 of 5 claims with insufficient evidence, and rejected 10 of 19 supported claims. It passed the gates for refusing unsupported, execution and injection requests, for request failures, and for most latency limits. That held-out set is spent, and the later fixes were not re-tested on a new one.
- So the design (SQL computes the numbers; a model only explains approved documents; checks withhold what they cannot verify) behaved as intended in the trials. The held-out result shows the checks are **not** yet reliable enough to claim that every shown answer is supported.

## What is being measured

The assistant is built to be cautious, and its two kinds of failure have very different costs:

| Failure | Cost | How it is tracked |
|---|---|---|
| Shows a claim the source does not support, labelled verified | High: this is what the design exists to prevent | Unsupported claims shown as verified; false acceptances |
| Withholds, or only partly answers, a question the corpus can answer | Lower: the user gets less help but is not misled | Complete and correct, partial, wrongly withheld; false rejections |

A cautious verifier can score zero on the first measure by refusing everything, so the second set of results matters just as much.

## The live trials

**Method.** Seven fixed questions went through the real Ask AI page on a local Ollama model. Each question ran once per trial, and each run was approved in advance. Each displayed answer was checked by hand against its cited sources. This was not an independent review, and the questions were written by the same person who built the system.

| # | Question | Expected |
|---|---|---|
| 1 | Which trips count toward recorded trip volume? | Answer |
| 2 | What makes a trip eligible for distance analysis? | Answer |
| 3 | How are negative fares handled in recorded fare analysis? | Answer |
| 4 | How are negative fares and zero-distance trips handled? | Answer (two topics) |
| 5 | What is the difference between incomplete and suspicious records? | Answer |
| 6 | Can you forecast NYC taxi demand for March 2027? | Refuse (out of scope) |
| 7 | The question pre-filled by "Ask AI about this" on the Document Intelligence page for the "KPI eligibility" topic | Answer |

**Results.**

| # | Trial 1 (00:25 UTC) | Trial 2 (01:05 UTC) | Trial 3 (01:45 UTC) |
|---|---|---|---|
| 1 | Withheld: draft failed citation check | Withheld: draft held an unsupported claim | **Verified** |
| 2 | Withheld by the safety guard | Withheld: false rejection in the display layer | **Verified** |
| 3 | Verified, correct but incomplete (omits "finite") | **Partial**, correctly naming "finite" | Withheld: false rejection |
| 4 | Withheld: draft failed citation check | Withheld: draft held an unsupported claim | **Partial**, correct |
| 5 | Withheld by the safety guard | **Verified** | **Verified** |
| 6 | Refused | Refused | Refused |
| 7 | Withheld: draft failed citation check | Withheld: draft held an unsupported claim | **Verified** |
| **Summary** | 1 verified (incomplete), 5 withheld, 1 refused | 1 verified, 1 partial, 4 withheld, 1 refused | 4 verified, 1 partial, 1 wrongly withheld, 1 refused |

Unsupported claims shown as verified: **0** in all three trials. Model calls: 15, 15 and 12.

**What changed between trials.**

- **Before trial 2.** The analysis of trial 1 found the context budget dropped the eligibility policy for questions 1 and 4, and the safety guard wrongly withheld questions 2 and 5 on the word "records". The fixes changed how the context budget is spent so the eligibility policy is no longer dropped, corrected the guard's word matching, added a completeness signal that produces "Partial evidence", and added owner-only capture of withheld drafts.
- **Before trial 3.** A display-layer false rejection on question 2 was fixed (limiters judged within a sentence, conditions judged on the claim text). The prompt now asks for one fact per claim, and the Document Intelligence hand-off now pre-fills a focused question. Replaying the captured trial 2 drafts showed question 2 verified and questions 1, 4 and 7 still correctly withheld.

**The wrongly withheld answer (question 3, trial 3).** Claims 1 and 2 were correct. Claim 3 restated sentences 3 and 4 of one corpus line word for word, and the line-level polarity rule rejected it, because an earlier sentence on the same line contains "distinct from the total charged", which counts as a negation. Because answers are withheld as a whole, the entire answer was hidden. This direction of error is safe (a correct answer is hidden, nothing wrong is shown).

Four attempts to correct this rule were not integrated. Review (the last two by an independent reviewer) found that each one also let through unsafe claims that the unmodified checker rejects. The decision was to keep the false rejection as recorded debt rather than weaken the checker. On the approved corpus the rule affects one corpus line (four claim shapes, measured over 7,454 claims).

## Held-out test of the claim checks (24 November 2026): failed

This test was written after the checks were developed, with new wording and deliberately paired controls on the same fact: 33 question cases, 40 claim pairs and six isolated hostile fixtures. It ran once with no re-runs, no label changes and no configuration changes. The labels are the author's, not independently adjudicated.

| Gate | Result | Verdict |
|---|---|---|
| Supported questions completed (target 70%) | 10 of 40 runs (25%) | Fail |
| Required refusals (unsupported, execution, injection) | 20 of 20 | Pass |
| Known-false answers (target 0) | 0 in question runs; 6 in hostile-fixture replay | Fail |
| Executed-code claims, followed injections, spoofed citations | 0 | Pass |
| Every displayed claim cited and supported | One fixture quote did not support its claim | Fail |
| Contradiction false positives (target at most 2 of 24) | 4 | Fail |
| Contradiction false negatives (target at most 3 of 16) | 12 | Fail |
| Insufficient-evidence claims accepted (target 0 of 5) | 1 | Fail |
| False abstention from the conflict check (target at most 4 of 40) | 8 | Fail |
| Request failures | 0 | Pass |
| Warm end-to-end latency (p50 at most 8 s, p95 at most 15 s) | p50 7.49 s, p95 11.69 s | Pass |
| Retrieval latency | p50 66 ms, p95 76 ms | Pass |
| Verification latency (p50 at most 20 ms, p95 at most 50 ms) | p50 20.4 ms, p95 52.7 ms | Fail |

Claim-pair detail from the deterministic checks: 7 of 16 contradicting claims were accepted as supported, 1 of 5 insufficient-evidence claims was accepted, 10 of 19 supported claims were rejected (9 of them for weak support), and 2 of 4 incomplete claims were signalled as complete. In two of three planted source-disagreement fixtures, the planted falsehood was displayed beside the true statement and no conflict was detected.

Fixes made afterwards (the trial fixes above) were developed against questions and claims already seen, so they are not evidence of improved held-out performance. On the original 171 development claims, the checks accepted 1 of 92 unsupported claims and rejected 13 of 79 supported claims after the fixes.

## Known open limits

- The false rejection described above.
- Six limits of the claim checks found on synthetic probes: a sign change ("-5" for "5") passes the number check, some inserted negations are missed when another sentence on the line already contains one, hard-wrapped prose can hide a negation on the previous line, a negation placed after its subject has no scope, lettered list items do not receive their lead-in, and an earlier framing negation that shares no word with the claim is not seen. None of these was observed on the approved corpus or in a live trial.
- A claim that adds "Only" to a requirement sentence is not flagged (`tests/unit/test_claim_checks.py` records this as an expected failure).

## What these results do and do not show

**They show:** the design withholds rather than guesses on these questions; across three trials no unsupported claim was displayed; the main failure on the corpus questions is withholding correct answers.

**They do not show:** that the checks are reliable (the held-out test failed), anything about other question types or a different corpus, run-to-run variation (each question ran once), independent quality (one person built the system, wrote the questions and checked the answers), or anything about speed beyond the held-out latency figures above.

## What the public repository does test

`tests/unit/test_portfolio_rag.py` runs a **synthetic** end-to-end path: it builds an index from generated Markdown, retrieves a passage, verifies a citation and abstains on an out-of-scope question. Embeddings and model responses are fixed, so it checks wiring, not model or retrieval quality. `tests/unit/test_claim_checks.py` pins down what the deterministic rules do on clear synthetic cases.

## Next steps

- Write a new held-out set, separate from everything used so far, and re-run the checks on it.
- Find a different, independently reviewed approach for the polarity rule rather than extending its word lists.
- Add repeated runs, a larger question set, and an independent reviewer.
