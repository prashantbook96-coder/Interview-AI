Interview AI
Voice-First AI Mock Interview & Career Preparation Platform

Practice interviews out loud, receive evidence-based feedback, and turn your performance into a focused preparation plan.
Interview AI is a branded, actively developed project built on an existing open-source foundation. This repository includes upstream code and project components alongside project-specific changes. See the licensing and attribution files before copying, redistributing, or using it commercially.

Overview
Interview AI helps candidates rehearse realistic spoken interviews and review their performance afterward. Its workflow connects preparation, a live interview, and structured feedback:
1. Prepare — provide candidate background and a job description or target role.
2. Plan — build a tailored interview plan with relevant topics and a difficulty progression.
3. Practice aloud — conduct a voice-based interview with an AI interviewer.
4. Review — inspect the interview transcript and structured evaluation.
5. Improve — use feedback, suggested answers, and coaching guidance to prepare for another attempt.
The project is intended for interview practice and career readiness. It is not a hiring decision system and should not be used to make employment eligibility or rejection decisions.
Key capabilities
- Candidate and role/job-description based interview preparation
- Personalized interview planning and follow-up questions
- Real-time voice interview experience using LiveKit/WebRTC components
- Speech-to-text, language-model, and text-to-speech provider adapters
- Interview transcript and session workflow
- Structured performance report, rubric-oriented scoring, and coaching feedback
- Web application built with Next.js, React, and TypeScript
- Python API and interview-agent services built with FastAPI
- Shared TypeScript/Python data contracts and schemas
- Testable offline workflows using mock adapters where supported
- Provider configuration designed to allow supported integrations to be switched
Feature availability depends on the current configuration, provider credentials, and the maturity of each integrated component. Do not assume every optional or planned feature is production-ready.
Technology stack
Area	Technologies
Web application	Next.js, React, TypeScript
API and agent services	Python, FastAPI
Voice and real-time transport	LiveKit Agents, WebRTC
AI / language models	Gemini integration and configurable LLM adapters
Speech services	Configurable STT/TTS adapters, including Deepgram integrations
Shared contracts	TypeScript schemas and corresponding Python/Pydantic models
Workspace tooling	pnpm, Node.js, uv
Optional knowledge and storage services	LightRAG and other configured supporting services
Versions and provider choices may change as the project evolves. Refer to package manifests, lockfiles, and environment examples for the current implementation.
Architecture at a glance
The application is organized around a preparation → live interview → post-interview feedback workflow.
- Web app (apps/web) — candidate-facing screens and interview/report experience.
- Agent/API (apps/agent) — interview orchestration, preparation logic, live-agent integration, and report generation.
- Shared contracts (packages/shared) — data structures and schemas shared across the web and Python services.
- Knowledge service (services/lightrag) — optional knowledge/retrieval sidecar where configured.
- CLI and project tooling (cli/) — setup and workspace utilities where available.
The preparation and evaluation stages can use stronger, slower model calls, while the live interview path is designed around responsiveness. Exact runtime behavior depends on the selected adapters and services.
Local development
Requirements
- Node.js 20 or later (Node 22 recommended)
- pnpm (use the version specified in the repository's package metadata)
- Python 3.11 or later
- uv
- Provider credentials for real AI/voice integrations
- Docker, if using the containerized stack
Start the web application
From the repository root:
pnpm install
pnpm --filter @deepinterview/web dev --port 3002
Then open:
- Web app: http://localhost:3002
The workspace package name may retain upstream naming internally even though the user-facing product is Interview AI.
Start the Python API
In a separate terminal, from the repository root:
uv sync --directory apps/agent --extra livekit --extra gemini
uv run --directory apps/agent python -m deepinterview_agent.app
Then check:
- API: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
Some integrations require additional environment configuration and credentials. Use the repository's environment examples and configuration documentation. Never commit API keys, passwords, tokens, or populated environment files.
Docker
For the containerized setup, consult the repository's Docker Compose files and current deployment documentation. Confirm the required environment variables and service profiles before starting optional voice-worker or external-provider services.
Configuration
Provider selection and service URLs are configured through environment variables and project configuration files. Examples may include LLM, STT, TTS, LiveKit, and knowledge-service settings.
- Use the provided .env.example or documented environment templates as a starting point.
- Keep secrets in local environment files or a secrets manager.
- Do not paste secret values into issues, screenshots, README files, or commit history.
- Check the provider's current terms, pricing, supported languages, and data handling before use.
Testing and quality checks
Run the checks appropriate to the area being changed. Common workspace checks include:
pnpm build
pnpm test
uv run --directory apps/agent pytest
These commands may require dependencies to be installed first. Tests using mock adapters can validate offline behavior; passing offline tests does not by itself prove that cloud voice providers or every production integration works end to end.
Privacy, safety, and responsible use
- Treat CVs, job descriptions, transcripts, and reports as personal information.
- Use provider integrations only after reviewing their data-handling and retention terms.
- Avoid sharing candidate data without permission.
- Interview AI is a practice and coaching aid, not a guarantee of employment or interview success.
- Scores and feedback are model-generated estimates and should be interpreted as guidance, not objective measures of a person's worth or hiring suitability.
- Do not use the project for automated hiring rejection, protected-trait inference, accent/personality assessment, or other high-impact employment decisions.
Project status
Interview AI is under development. The repository contains an existing upstream codebase, project-specific branding and modifications, and integrations whose readiness varies by configuration. Check the code, tests, documentation, and release notes for the actual status of a feature before relying on it.
Contributions and issue reports
Please include enough detail to reproduce a bug, while removing API keys and personal candidate data from logs or screenshots. For substantial changes, describe:
- What problem is being solved
- What files or components are affected
- How the change was tested
- Any provider, privacy, security, or compatibility implications
Before contributing or redistributing code, read LICENSE, NOTICE, THIRD_PARTY_NOTICES.md, and INTERVIEW_AI_LICENSE.md.
