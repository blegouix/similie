# Codex PR assistant (experimental)

Submit a normal GitHub review on an owner-authored, same-repository PR targeting
main, then post exactly `/codex fix-review` in the PR Conversation. The existing
AI Review and regular CI workflows remain unchanged.

## One-time setup

1. Register one dedicated Linux GPU self-hosted runner with label `codex-pr`.
   It needs Docker (local daemon at `/var/run/docker.sock`), NVIDIA Container
   Toolkit, git, Git LFS, gh, jq and flock. Use a disposable isolated VM or
   dedicated machine with no unrelated data, workloads or credentials.
2. In GitHub Settings → Environments, create `codex-pr-assistant` with the
   environment secret `OPENAI_API_KEY` and `codex-pr-publish` with the environment
   secret `CODEX_PUSH_TOKEN` (fine-grained token with Contents: write on this
   repository). The latter is only used on a GitHub-hosted runner so regular CI
   can be triggered by its push. Restrict both environments to the default
   branch; consider required reviewers, especially for the repair environment.
3. Merge this workflow into main. No repository configuration variables or
   manually built Docker images are required.

Public repository runners can be targeted by other workflows; a label alone
is not an access boundary. Restrict access at runner-group level where possible;
otherwise consider a private automation repository before deploying. Only
trusted owner branches are accepted by this workflow.

## Behavior

Each authorized invocation automatically builds `similie_codex:latest`
from the trusted default-branch `docker/codex_pr/Dockerfile`, using normal
Docker layer caching. The image contains Codex CLI, Node.js, Git, Docker CLI
and Buildx, not the project toolchain. Codex reads the PR's `AGENTS.md` and
autonomously manages its development environment, images, compilation, tests
and any required simulations. The workflow does not select or build a project
image, supply a CMake command, or require prebuilt project dependencies.
No helper wrapper is required; ordinary Docker commands work.

The agent receives the source at its real host path under
`$RUNNER_WORKSPACE/codex-pr/<PR>/source`, with the same absolute path visible
inside its container. Its Docker socket launches sibling containers through
the host daemon. Each PR retains its source checkout, home and designated
`agent_build/` and `agent_build_cpu/` directories across invocations.
Tracked source is reset to the authorized head and other untracked files
are cleaned before each run. Builds should use the current UID/GID so files
remain writable. The agent must determine when a changed toolchain or image
requires reconfiguration or a fresh build. Rebuilding the Codex image does
not invalidate the PR's build directories.

Codex reads unresolved inline owner feedback and non-dismissed owner review
submission bodies. It must build and run relevant tests after its final
changes, report the executed commands and results, and report blocked if it
cannot validate or if human architectural approval is required by AGENTS.md.
A structured completion report gates the patch: only changes reported as
validated are sent to the hosted publisher. The publisher applies the patch,
commits it, and pushes with an exact head lease. Review threads remain open
for the human reviewer. There is no automatic commit on failure or no-op.
The report and patch are attached to the workflow run. Validation is now
agent-directed and self-reported, not an independent fixed build/test gate;
regular CI remains authoritative.

## Security and maintenance

**The dedicated VM is the security boundary, not the Codex container.**
Access to the Docker socket is effectively root-equivalent on rootful Docker.
The agent can access host files and other containers; Docker capability
dropping is not a security boundary in this configuration. Do not deploy on
a shared or credential-bearing machine. The agent has its own OpenAI key
and outbound network; it must not forward credentials to sibling containers.
The push token stays in the hosted publishing environment. Treat review text
and source as untrusted input. Never enable this for forks or arbitrary
contributors. Inline thread pagination is supported, but only the first 100
comments per thread are retrieved. Older submission bodies may be included
again. Changes to CI configuration, submodules or symlinks are rejected.

Test with a small owner PR, a simple inline review and two successive commands
to check incremental build reuse. Review the Actions logs and pushed diff.
Detailed Codex logs stay on the runner. The PR cache is separate from regular
CI. After a PR closes, remove its directory manually when no repair job holds
the lock. Monitor disk usage. Automatic workspace cleanup is not implemented.
