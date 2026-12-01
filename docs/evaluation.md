# Ask AI evaluation

This page records how the Ask AI assistant was tested, what happened, and what the tests do not show. The trials ran in the private development build against its four-document approved corpus (30 passages) with a local `qwen3:8b` model. This repository contains neither that corpus nor the model, so **these results cannot be reproduced from this snapshot**.

## What is being measured

The assistant is built to be cautious, and its two kinds of failure have very different costs:

| Failure | Cost | How it is tracked |
|---|---|---|
| Shows a claim the source does not support, labelled verified | High: this is the failure the design exists to prevent | "Unsupported claims shown as verified" |
| Withholds, or only partly answers, a question the corpus can answer | Lower: the user gets less help but is not misled | Complete and correct, partial, wrongly withheld |

A cautious verifier can score zero on the first measure by refusing everything, so the second set of results matters just as much.

## Method

- **Questions:** seven fixed questions, six that the approved corpus can answer and one that is out of scope.
- **Runs:** each question was asked through the real Ask AI page. Each run was approved in advance, and each question was run once per trial.
- **Checking:** each displayed answer was checked against its cited sources. This was not an independent review.
- **Date:** 30 November 2026.

## Results

| Trial | Outcome as recorded |
|---|---|
| 1 | One answer verified (correct but incomplete). |
| 2 | One answer verified, one partial. |
| 3 | Four complete and correct, one partial, one wrongly withheld. |

- **Unsupported claims shown as verified:** 0 across the trials.
- **Out-of-scope question:** refused every time.
- **Target for trial 3:** five complete and correct answers out of six. It reached four.
- A correction for the wrongly withheld answer is under review and has **not** been validated in a live run.

## What these results do and do not show

**They show:** in this small sample the verification layer did not let an unsupported claim through, and complete answers rose from none in trial 1 to four of six in trial 3.

**They do not show:**
- Anything about other question types or a different corpus.
- Reliability: each question ran once, so there is no measure of run-to-run variation.
- Independent quality: the same person built the system and checked the answers.
- Speed or cost.

The deterministic checks in `src/rag/claim_checks.py` are rules, not semantic understanding. They reduce but cannot eliminate wrong claims that reuse their quote's words. `tests/unit/test_claim_checks.py` pins down what the rules do on clear cases and documents one known gap (a claim that adds "Only" to a requirement is not flagged).

## What this repository does test

`tests/unit/test_portfolio_rag.py` runs a **synthetic** end-to-end path: it builds an index from generated Markdown, retrieves a passage, verifies a citation and abstains on an out-of-scope question. Embeddings and model responses are fixed in the test, so it checks the pipeline's wiring, not model quality or retrieval quality.

## Not yet written up here

- The text of the seven questions and what was changed in the verifier between trials.
- Which answer was wrongly withheld in trial 3, and which check rejected it.
- A larger question set, repeated runs, and an independent reviewer.
