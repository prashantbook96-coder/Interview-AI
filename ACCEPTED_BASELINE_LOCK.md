# Interview AI — Accepted Working Baseline & Core System Lock

**Status:** ACCEPTED WORKING BASELINE / CORE SYSTEM FROZEN / DEVELOPMENT PAUSED
**Authorized Future Scope:** UI & BRANDING CHANGES ONLY
**Recorded On:** 2026-12-17
**Repository:** `DeepInterview-main`
**Git HEAD:** `7d37e1a` (`chore: establish original DeepInterview baseline`)
**Working Tree Status:** `56` modified tracked files + `10` untracked entries (`66` entries before adding `ACCEPTED_BASELINE_LOCK.md`; all uncommitted changes preserved, nothing staged/committed/pushed)

---

## 1. Accepted Working Baseline

The real-interview implementation has been validated end-to-end and accepted as the working baseline:

- **Voice Pipeline & Latency:** LiveKit Cloud worker (`deepinterview-interviewer`), `MultilingualModel` semantic end-of-turn (`register_turn_detector()`), Deepgram `nova-3` STT, Deepgram `aura-2-andromeda-en` streaming English TTS (`TTS_PROVIDER=deepgram` with Hindi Gemini TTS routing), and Gemini `gemini-3.5-flash-lite` live LLM.
- **Dana Adaptive Interviewer:** Analyzes candidate answers, acknowledges strong responses, provides concise clarifications for incomplete/incorrect answers, and asks relevant follow-up questions (`apps/agent/src/deepinterview_agent/live/interviewer.py`).
- **Coding-Round Reliability:** Bounded `20.0s` opener timeout with direct `session.say(...)` coding-question delivery and `@session.on("error")` LLM rate-limit recovery (`apps/agent/src/deepinterview_agent/live/handoffs.py`, `apps/agent/src/deepinterview_agent/worker.py`).
- **Preparation & Real-CV Startup:** `Settings.gemini_model = "gemini-3.5-flash-lite"`, transient `max_retries=1` in `get_llm()`, and `CandidateProfile.seniority` normalization (`apps/agent/src/deepinterview_agent/core/config.py`, `core/adapters/llm.py`, `shared_models.py`).
- **Transcript & Report Pipeline:** Synchronized `live-result` persistence, Wave 1 batched evaluation/model-answer scoring, database persistence, and report polling/display (`apps/agent/src/deepinterview_agent/post/`, `api/session.py`, `apps/web/components/report/scoring-poll.tsx`).

---

## 2. Strictly Frozen Core Systems

The following components are **LOCKED** and must **NOT** be altered without explicit project-owner approval:

- Dana's adaptive interviewer behavior and prompts (`live/interviewer.py`)
- Interview question generation, selection, stages, and transition logic (`prep/`, `live/director.py`, `live/state.py`)
- Coding-round handoff and recovery (`live/handoffs.py`)
- LiveKit integration, STT/LLM/TTS pipeline, and worker lifecycle (`worker.py`)
- CV and job description processing (`prep/cv_extract.py`, `prep/nodes.py`, `core/validation.py`)
- Session creation, transcript persistence, and backend APIs (`api/`, `core/persistence/`)
- Report generation, evaluation, scoring, coaching, and database schemas (`post/`, `shared_models.py`, `packages/shared/`)

---

## 3. Accepted Implementation & Configuration Snapshot

- **Modified Core Backend Files (Preserved Uncommitted):**
  - `apps/agent/src/deepinterview_agent/api/{session,views}.py`
  - `apps/agent/src/deepinterview_agent/core/{config,deps,validation}.py`
  - `apps/agent/src/deepinterview_agent/core/adapters/{llm,mock,search}.py`
  - `apps/agent/src/deepinterview_agent/live/{handoffs,interviewer}.py`
  - `apps/agent/src/deepinterview_agent/post/{__init__,evaluator,language_coach,prompts,report}.py`
  - `apps/agent/src/deepinterview_agent/prep/{__init__,nodes,state}.py`
  - `apps/agent/src/deepinterview_agent/shared_models.py`, `worker.py`
- **Modified Frontend & Shared Files:** `apps/web/app/report/[id]/page.tsx`, `apps/web/components/report/scoring-poll.tsx`, `apps/web/components/session/prep-summary.tsx`, `apps/web/lib/session.ts`, `packages/shared/src/*.ts`, `packages/shared/schema/*.json`
- **Tests & Artifacts:** `apps/agent/tests/*` (`107 passed` across `test_worker_livekit.py`, `test_live.py`, `test_score.py`, `test_report_regression.py`, `test_prep.py`), `apps/web/test/*`, `review_packages/`, `InterviewPro_AI_Milestone_5_3_1_*.zip`
- **Active Provider Configuration (Non-Secret):** `LLM_PROVIDER=gemini`, `STT_PROVIDER=deepgram`, `TTS_PROVIDER=deepgram`, `GEMINI_TTS_MODEL=gemini-2.5-flash-preview-tts`, `gemini_model=gemini-3.5-flash-lite`, `gemini_model_live=gemini-3.5-flash-lite`, `gemini_model_score=gemini-3.5-flash-lite`.

---

## 4. Development Services Stopped

All Interview AI background development services have been gracefully stopped (logs, `.env*`, dependencies, and databases preserved):

| Service | Task ID | Command | Final Status |
|---|---|---|---|
| Next.js Frontend (`:3000`) | `task-931` | `pnpm --filter @deepinterview/web dev` | **STOPPED** |
| FastAPI Backend (`:8000`) | `task-2128` | `uv run --project apps/agent --env-file .env uvicorn deepinterview_agent.app:app --host 127.0.0.1 --port 8000` | **STOPPED** |
| LiveKit Worker | `task-2171` | `uv run --project apps/agent --env-file .env python -m deepinterview_agent.worker start` | **STOPPED** |

---

## 5. Authorized Future Scope & Rules

- **Authorized:** UI improvements, frontend visual refinements, and branding updates (replacing `DeepInterview` branding, name, logo, labels, and presentation elements with **Interview AI**).
- **Prohibited Without Explicit Approval:** Any change to core interview logic, prompts, LiveKit worker, prep/scoring pipelines, APIs, or shared schemas. If a UI change appears to require touching core logic, **stop and request explicit project-owner approval first**.

---

## 6. Resuming Development Safely

1. Verify `git status --short` preserves all existing uncommitted baseline work before making UI/branding edits.
2. Start services in order from repository root (FastAPI and LiveKit Worker with `BypassSandbox: true` for LiveKit Cloud / Gemini / Deepgram access):
   - **Next.js Frontend:** `pnpm --filter @deepinterview/web dev`
   - **FastAPI Backend:** `uv run --project apps/agent --env-file .env uvicorn deepinterview_agent.app:app --host 127.0.0.1 --port 8000`
   - **LiveKit Worker:** `uv run --project apps/agent --env-file .env python -m deepinterview_agent.worker start`
3. Restrict edits strictly to frontend presentation (`apps/web/`) unless explicitly authorized otherwise.
