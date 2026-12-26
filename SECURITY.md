Interview AI — Security Policy
Project: Interview AI
Developer / Maintainer: Prashant Patel
Repository: https://github.com/prashantbook96-coder/Interview-AI


Interview AI is an AI-powered, voice-first mock interview and career-preparation platform. Depending on configuration and usage, it may process CVs/resumes, job descriptions, interview transcripts, session reports, account information, provider credentials, and voice-session data.

Security and privacy are important. This policy explains how to report potential vulnerabilities and how to handle sensitive project information responsibly.

1. Reporting a Security Vulnerability
Please do not disclose suspected security vulnerabilities in public GitHub Issues, Discussions, pull requests, or public posts. Public disclosure before a fix is available may put users, data, or deployments at risk.

For private reporting, use GitHub's repository security reporting feature if it is enabled. Otherwise, contact the project maintainer through a private channel and request a secure reporting address.

Security contact: REPLACE_WITH_A_MONITORED_SECURITY_EMAIL

Do not send sensitive personal information, real credentials, or production data in an initial report. If you need to include evidence, redact secrets and candidate information wherever possible.

Please include, when available:
- A concise description of the suspected vulnerability and its potential impact.
- The affected area, such as apps/web, apps/agent, services/lightrag, cli, packages/shared, configuration, infrastructure, or a dependency.
- The version, commit, branch, or environment where the issue was observed.
- Reproduction steps or a minimal proof of concept.
- Relevant logs, request details, or screenshots, with credentials and personal data redacted.
- Any suggested mitigation, if known.
We will review reports as reasonably practicable, acknowledge them when possible, and communicate about investigation and remediation. Please allow reasonable time for assessment and a fix before public disclosure.

2. Responsible Disclosure
When researching or reporting a potential vulnerability:
- Test only systems, accounts, and data that you own or are explicitly authorized to assess.
- Do not access, alter, copy, or delete another person's data.
- Do not disrupt services, degrade availability, or perform destructive testing.
- Do not use social engineering, phishing, or physical attacks against project contributors or users.
- Do not publish exploit details or sensitive evidence before coordinating disclosure with the maintainer.
- Stop testing and report promptly if you encounter real user data, credentials, or other sensitive information.
We appreciate responsible security research. Reporter attribution may be included in acknowledgements or release notes with the reporter's consent; anonymous reporting is welcome.

3. Supported Versions and Development Status
Interview AI is under active development and may not yet have a stable, generally available release. Security fixes and support commitments depend on the project's release and maintenance status.
Version / branch	Security support
Current maintained branch or release	Fixes may be provided as project maintenance allows
Older commits, forks, or local modifications	Not guaranteed to receive security fixes
Use the latest project-maintained version when possible. No formal response-time or backport guarantee is made by this policy. A version support matrix should be updated when official releases and maintenance windows are established.

4. Secrets and Configuration
Keep credentials and sensitive configuration out of source code and version control.
- Never commit .env, .env.local, real API keys, access tokens, passwords, private keys, or service credentials.
- Commit only example configuration files containing clearly fake or placeholder values, such as .env.example.
- Keep .env files ignored by Git and verify staged changes before committing.
- Provide provider credentials through environment variables or approved secret-management systems, not hard-coded defaults.
- Keep server-side credentials, including Supabase service-role keys, out of browser code, client bundles, and NEXT_PUBLIC_* variables.
- Do not include secrets in issues, pull requests, screenshots, terminal recordings, logs, or documentation.
- If a credential is exposed or committed, treat it as compromised: revoke or rotate it promptly, then remove the exposed value from the repository and history as appropriate. Removing it from Git history alone does not make the credential safe.
Before pushing, review:
git status --short
git diff --cached

5. Personal Data and Interview Content
Interview AI may handle sensitive or personally identifying candidate information. During development, testing, demonstrations, and bug reporting:
- Prefer synthetic or anonymized CVs, job descriptions, transcripts, and reports.
- Do not commit real candidate documents, interview recordings, transcripts, or account data.
- Redact names, email addresses, phone numbers, access tokens, and other identifying details from diagnostic material.
- Do not use data you are not authorized to access or process.
- Limit access to local files, logs, and test datasets that contain personal information.
- Avoid collecting or retaining more personal data than is needed for the task.

6. Third-Party Services and Dependencies
Interview AI may rely on external AI providers, speech services, hosting, storage, authentication, or other integrations.
- Review provider security and privacy requirements before enabling an integration.
- Store credentials securely and use the minimum permissions required.
- Do not assume third-party services are covered by this repository's security policy.
- Keep dependencies reasonably up to date and review security advisories before upgrading or deploying.
- Report suspected vulnerabilities in third-party components to the relevant vendor or maintainer as well as informing Interview AI when the issue materially affects this project.

7. Deployment and Local Development
The repository's local development configuration is not a production security guarantee.

Before deploying Interview AI to a public or production environment, the operator should independently review authentication, authorization, data retention, logging, network exposure, secret management, storage permissions, provider configuration, and applicable privacy obligations.

Do not expose development servers, debug endpoints, credentials, or test accounts publicly unless they have been deliberately secured for that purpose.

8. Policy Updates
This policy may be updated as Interview AI's architecture, release process, deployment model, and security-reporting capabilities evolve.

Project: Interview AI
Maintainer: Prashant Patel
