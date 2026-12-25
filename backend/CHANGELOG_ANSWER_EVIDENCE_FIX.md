# QGen.AI — consolidated answer and source-evidence update

## What changed

- Descriptive expected answers are no longer placeholder text such as `Expected points: ... Reference: ...`.
- The generator selects a small set of relevant sentences from the uploaded source and uses them as an **extractive, source-grounded expected answer**.
- `sourceEvidence` stores the supporting source sentences separately from `answer` (the current implementation uses the same verbatim sentence set as the answer for descriptive questions, so it does not fabricate a paraphrase).
- Source references can now list multiple PDF pages when the selected evidence sentences are found on different pages.
- Removed the unconditional downgrade of every descriptive answer from `direct` to `partial`; the existing evidence verifier now determines the status.
- Added focused tests for relevance, answer/evidence separation, direct support, and multi-page source references.

## Important model limitation

The current project does not include a dedicated question-answering model. This patch intentionally uses extractive sentence selection rather than pretending the question-generation or summarization checkpoints are QA models. Therefore, answers are grounded in the uploaded material and may be less polished than a human-written exam solution, especially for questions requiring calculations, multi-step reasoning, evaluation, or original design. Those cases should remain teacher-reviewed. No paid inference API was added.

## Files changed

- `app/generator.py`
- `app/assessment.py`
- `tests/test_assessment.py` (adds a multi-page source-reference test)
- `tests/test_answer_evidence.py` (new focused tests)
- `CHANGELOG_ANSWER_EVIDENCE_FIX.md` (this file)

## Files intentionally unchanged

Authentication, database connection, API routes, schemas, frontend, environment configuration, and model configuration are unchanged.

## Validation performed

- Python bytecode compilation: passed.
- New answer/evidence tests: run separately and expected to pass.
- Existing assessment suite: some failures are already present in the supplied baseline (PaperConfig test cases request fewer total marks than questions, and two fallback-string expectations differ from the current implementation). These unrelated baseline tests were not modified as part of this patch.
- A full live model/PDF generation run was not performed; downloaded model availability and machine resources vary by environment.
