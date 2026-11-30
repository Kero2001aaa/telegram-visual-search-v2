# Telegram Visual Search — Agency Engineering Team

These repository-scoped GitHub Copilot custom agents adapt selected specialist instructions from **[msitarzewski/agency-agents](https://github.com/msitarzewski/agency-agents)** to this application's actual architecture and operating constraints.

## Available specialists

| Agent | Responsibility |
|---|---|
| `tvs-orchestrator` | Decomposes work, coordinates specialist review, reconciles evidence and controls release gates |
| `tvs-data-integrity` | Protects asset metadata, annotations, embeddings, checkpoints and idempotent ingest |
| `tvs-model-provenance` | Pins model artifacts, validates hashes and keeps embedding identities compatible |
| `tvs-search-quality` | Builds human-judged evaluation and retrieval quality gates |
| `tvs-quality-gate` | Independently checks diffs, regression tests and release evidence |
| `tvs-security-reviewer` | Reviews application security and secret-handling boundaries |

## How to use

The profiles are stored in `.github/agents/*.agent.md`. In a GitHub Copilot client that supports repository custom agents, check out this repository/branch and select or invoke the named specialist. The orchestrator can delegate bounded work to other agents when the host supports agent handoffs.

These files are instructions, not a daemon, remote service, MCP server or independently running AI models. They do not start work in the background. The host Copilot product provides the actual model and any subagent execution.

## Operating contract for this project

- Work on feature branches and open PRs for review.
- Do not merge to `main`, delete branches, change Render settings, trigger deployment, or mutate production databases without explicit user approval.
- Render is configured to auto-deploy commits pushed to `main`; merging there is a production deployment action.
- Do not invent test outcomes, upstream model SHAs, human judgments or production health.
- Preserve existing embedding/annotation data. Model keys, immutable revisions and preprocessing identities must match exactly.
- Treat real Telegram and physical-device checks as separate from unit/CI tests.

## Upstream and attribution

Upstream repository: https://github.com/msitarzewski/agency-agents

Upstream commit used as the source snapshot for this adaptation:
`8ae6164602c95ca78828b148b9052460ee426885`

Selected source profiles:
- `engineering/engineering-ai-data-remediation-engineer.md`
- `engineering/engineering-database-optimizer.md`
- `engineering/engineering-ai-engineer.md`
- `engineering/engineering-search-relevance-engineer.md`
- `engineering/engineering-code-reviewer.md`
- `engineering/engineering-minimal-change-engineer.md`
- `testing/testing-test-automation-engineer.md`
- `testing/testing-reality-checker.md`
- `testing/testing-evidence-collector.md`
- `security/security-appsec-engineer.md`

The agent profiles here are adapted project-specific instructions, not verbatim copies. The upstream project is MIT-licensed; see [LICENSE](LICENSE) for the included license text.
