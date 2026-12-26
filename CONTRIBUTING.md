# Contributing to Interview AI

Thank you for your interest in contributing to **Interview AI**, a voice-first AI-powered mock interview and career preparation platform.

This guide explains the development environment, repository structure, contribution expectations, testing practices, and submission workflow.

Interview AI combines interview preparation, adaptive mock interviews, voice interaction, feedback, and performance reporting to help candidates improve their interview readiness.

## 1. Development Setup

### Prerequisites

Before starting development, ensure you have the following installed:

- **Node.js 22** recommended. See `.nvmrc` for the project's configured version.
- **pnpm 11** for the JavaScript and TypeScript workspace.
- **Python 3.11+** for the backend and AI agent components.
- **uv** for Python dependency management.
- **Git** for source control.
- **Docker** when working with services that require containerized infrastructure.

### Local Development

Clone the repository and enter the project directory:

```bash
git clone https://github.com/prashantbook96-coder/Interview-AI.git
cd Interview-AI
```

Install the frontend and shared workspace dependencies:

```bash
pnpm install
pnpm build
```

Run the frontend locally:

```bash
pnpm --filter @deepinterview/web dev --port 3002
```

Frontend:

```text
http://localhost:3002
```

### Python Agent Setup

Install the Python agent dependencies:

```bash
uv sync --directory apps/agent --extra livekit --extra gemini
```

Run backend tests:

```bash
uv --directory apps/agent run pytest
```

Backend API:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### Environment Configuration

Interview AI uses environment variables for provider configuration, API credentials, and optional service integrations.

- Refer to `.env.example` for supported configuration variables.
- Keep API keys and credentials in local environment files.
- Never commit `.env`, `apps/agent/.env`, or `apps/web/.env.local`.
- Never expose private credentials in issues, pull requests, screenshots, or logs.

Some features require external AI providers or services to be configured before they can run.

## 2. Repository Structure

Interview AI is organized as a monorepo containing frontend, backend, shared contracts, AI workflows, and supporting services.

| Path | Responsibility | Technology |
|---|---|---|
| `apps/web/` | Frontend, authentication, CV upload, interview screens, preparation, and reports | Next.js, React, TypeScript |
| `apps/agent/` | AI interview agent, preparation and post-interview workflows, voice interaction, and provider adapters | Python, FastAPI, LiveKit |
| `packages/shared/` | Shared contracts, schemas, and data structures | TypeScript, Zod |
| `services/lightrag/` | Knowledge retrieval and supporting RAG infrastructure | Python, Docker |
| `cli/` | Command-line utilities and project initialization | TypeScript |
| `skills/` | Interview playbooks, role-specific preparation materials, and rubrics | Markdown, YAML |
| `scripts/` | Development, setup, and supporting automation | Mixed |
| `tests/` | Cross-component and automated tests | Mixed |
| `docs/` | Architecture, development, and deployment documentation | Markdown |

### Shared Contract Rule

The shared package defines important data contracts used by the frontend and backend.

When changing shared structures, ensure that the relevant Python models and TypeScript schemas remain consistent.

Changes to shared contracts should be reviewed carefully because they can affect multiple application components.

## 3. Contribution Guidelines

We welcome contributions that improve Interview AI's reliability, accessibility, usability, maintainability, and interview preparation experience.

Potential contribution areas include:

- Frontend usability and accessibility.
- Interview preparation workflows.
- Voice interaction reliability.
- AI provider integration and adapter improvements.
- Interview feedback and reporting.
- Testing and error handling.
- Documentation and developer experience.
- Language support and localization.
- Interview playbooks and role-specific preparation materials.

### Keep Contributions Focused

- Prefer small, reviewable changes.
- Avoid unrelated modifications in a single pull request.
- Explain the problem your contribution solves.
- Describe the implementation and relevant design decisions.
- Include tests or verification steps when appropriate.
- Avoid modifying frozen or accepted baseline functionality without explicit project approval.

## 4. AI Provider Integration

Interview AI may integrate with external AI, speech, and knowledge providers.

When adding or improving a provider integration:

- Keep provider-specific logic isolated where possible.
- Use existing adapter patterns and configuration conventions.
- Handle missing configuration and provider failures gracefully.
- Avoid exposing API keys or sensitive provider responses.
- Preserve the existing interview workflow and shared contracts.
- Add tests for error handling and fallback behavior where applicable.

Provider integrations should not introduce unnecessary blocking operations into the live interview response path.

## 5. Commit Messages and Pull Requests

Interview AI uses clear, descriptive commit messages inspired by Conventional Commits.

Recommended prefixes:

- `feat:` — New functionality.
- `fix:` — Bug fixes.
- `docs:` — Documentation changes.
- `chore:` — Maintenance and configuration.
- `refactor:` — Internal restructuring without intended behavior changes.
- `test:` — Test additions or improvements.
- `style:` — Formatting or style-only changes.

### Examples

```text
docs: customize contributing guide for Interview AI
feat: improve interview preparation workflow
fix: handle voice session connection failures
test: add interview report validation tests
chore: update development configuration
```

Keep commits focused and avoid combining unrelated changes.

### Pull Request Requirements

A pull request should include:

- A clear summary of the changes.
- The reason for the change.
- Relevant issue references, if applicable.
- Testing or verification performed.
- Any configuration or documentation updates required.
- Confirmation that no secrets or unrelated files were added.

## 6. Code Quality and Testing

### TypeScript and Frontend

- Follow the existing TypeScript conventions.
- Keep types explicit and maintainable.
- Follow the project's formatting and linting configuration.
- Avoid unnecessary changes to shared contracts.

Suggested checks:

```bash
pnpm lint
pnpm test
```

### Python and Backend

- Follow existing Python conventions.
- Use type hints where appropriate.
- Keep provider and workflow logic modular.
- Avoid introducing unnecessary dependencies.

Suggested test command:

```bash
uv --directory apps/agent run pytest
```

### Testing Expectations

Before submitting a contribution:

- Run the relevant tests.
- Verify the affected workflow locally when possible.
- Document any tests that could not be run.
- Do not claim tests passed if they were not executed.

## 7. Contributing Interview Playbooks

Interview AI may use role-specific preparation materials, interview playbooks, and evaluation rubrics.

Contributions should:

- Provide original or appropriately licensed content.
- Use generalized interview themes and preparation guidance.
- Avoid sharing confidential company interview materials.
- Avoid leaked question banks or private candidate information.
- Avoid copyrighted preparation content without permission.
- Avoid claiming that questions are guaranteed to appear in real interviews.

The objective is to help candidates practice and improve, not to reproduce confidential hiring materials.

## 8. Licensing and Contributor Responsibilities

Interview AI uses the MIT License for materials that are appropriately licensed under it.

By submitting a contribution, you confirm that:

- You created the contribution yourself, or have permission to submit it.
- You have the right to license your contribution under the applicable project terms.
- Your contribution does not knowingly violate third-party intellectual property rights.
- You will preserve required copyright, attribution, and licensing notices.

The repository may contain inherited code, third-party libraries, or integrations governed by separate license terms.

The MIT License does not automatically replace or override the licensing obligations of those components.

Please review the repository's `LICENSE` and applicable third-party notices before contributing.

## 9. Security and Responsible Development

Never commit:

- API keys or provider credentials.
- Passwords, tokens, or private certificates.
- Personal candidate information.
- Confidential interview transcripts.
- Sensitive production configuration.

For security-sensitive issues, use the reporting instructions in `SECURITY.md` rather than publicly disclosing details in an issue or pull request.

Interview AI is intended for interview practice and career preparation. Contributions must not introduce unsupported hiring guarantees, deceptive scoring claims, or discriminatory candidate evaluation.

## 10. Community Standards

All contributors are expected to follow the project's `CODE_OF_CONDUCT.md`.

We aim to maintain a respectful, inclusive, constructive, and professional development environment.

## 11. Getting Help

For questions or development discussions:

- Open a GitHub issue for bugs or feature requests.
- Use pull requests to propose code and documentation changes.
- Review the project's README and architecture documentation before making significant changes.
- Provide enough context for maintainers to reproduce and understand an issue.

Thank you for helping improve **Interview AI**.

Your contributions help make interview preparation more accessible, practical, and useful for candidates.

**Project:** Interview AI  
**Developer / Maintainer:** Prashant Patel  
**Repository:** https://github.com/prashantbook96-coder/Interview-AI
