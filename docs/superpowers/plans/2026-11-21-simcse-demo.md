# SimCSE Vietnamese Demo Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans. Track completion below.

**Goal:** Build a local Vietnamese web demo comparing the two existing SimCSE checkpoints.

**Architecture:** Streamlit UI calls a separate inference module. Models load lazily and are reused; original scripts remain unchanged. Tests use small deterministic encoders instead of downloading checkpoints.

**Tech Stack:** Python 3.12, Streamlit, sentence-transformers, PyVi, NumPy, pytest.

**Spec:** Scope accepted in conversation: compare two sentences and retrieve similar sentences, supervised/unsupervised side by side. Builder choice: Streamlit, local CPU inference, no hosted service.

## Global Constraints
- Keep sup.py and unsup.py unchanged.
- Use exact checkpoint IDs from original scripts; apply PyVi segmentation before encoding.
- No model load on page open; reuse models across submissions.
- Show cosine in [-1, 1], not probability or measured model accuracy.
- Limit each sentence to 2,000 characters and retrieval to 100 candidates.
- Vietnamese interface; explain initial download, local processing and truncation.
- No git operations: workspace is not a git repository.

## Design
- White workspace, navy ink #15324F, blue #2257B5, teal #11746C, pale blue #EDF3FA, border #D5DFEB.
- System sans-serif body; restrained Georgia heading. No external fonts or assets.
- Left-aligned title and task tabs; two-column sentence input and two-column results, stacking on mobile.
- Tables rather than charts; keep cosine interpretation next to results.
- Forms batch input; results remain explicitly tied to submitted text, never silently attached to edited input.

## Review Focus
- Blank input must not trigger downloads.
- One checkpoint failing must not hide the other result.
- Stable ranking on tied scores; duplicate candidates retained.
- Nonfinite or zero embeddings must produce actionable errors.
- Reruns must not reload models or relabel old results as new inputs.

### Task 1: Inference and validation
**Files:** Create inference.py, tests/test_inference.py, requirements.txt.
**Interfaces:** compare_sentences(model_key, left, right) returns PairResult; search_sentences(model_key, query, candidates, top_k) returns SearchResult. Shared validation rejects empty/oversized input before loading.
- [x] Write tests for cosine, ranking, PyVi preprocessing, checkpoint mapping, lazy load/reuse, validation, malformed embeddings.
- [x] Run tests; confirm failure because inference module absent.
- [x] Implement lazy model loader, locked CPU encoding, cosine, validated pair/search results.
- [x] Run inference tests; expect all pass.

### Task 2: Web demo and usage
**Files:** Create app.py, tests/test_app.py, .streamlit/config.toml, README.md, .gitignore.
**Interfaces:** UI consumes Task 1 functions; uses session_state for per-task snapshots and per-model errors.
- [x] Write AppTest checks for initial no-download page, pair/search submit, blank input, partial failure and rerun snapshots.
- [x] Run tests; confirm missing app failure.
- [x] Implement Vietnamese tabs/forms, side-by-side result tables, explanations and recoverable errors.
- [x] Add install/run instructions and dependency configuration.
- [x] Run full pytest suite and compile check.
- [x] Launch app locally, verify HTTP health and browser layout if available.
- [ ] Fresh review of new files; fix important findings with regression tests.

## Execution ledger
- User said “ok tiếp tục đi” following offer to choose defaults and code immediately; proceed inline without further design questions.
- No git repository; no worktree, commit, branch, or git-based bookkeeping.
- Tests intentionally avoid checkpoint downloads; live model results require Hugging Face weights on first use.
- Task 1: complete — 19 inference tests passed after initial missing-module failure.
- Task 2 verification: 26 total tests passed; compileall passed; real PyVi segmentation and ML-library imports passed.
- Browser: desktop and 390px mobile screenshots inspected, pair blank-input error verified, retrieval tab verified, no horizontal overflow, browser console has zero errors/warnings.
- Server: http://127.0.0.1:8501/_stcore/health returned ok; left running for user.
- Fresh read-only reviewer running; no live checkpoint download performed.
