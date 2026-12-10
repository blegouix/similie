<!--
SPDX-FileCopyrightText: 2026 Baptiste Legouix
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# codex-pr-assistant (experimental)

On an owner-authored, same-repository PR targeting main, submit a review or
post a Conversation comment with `/codex address_review` on its own line at
the beginning, end or anywhere in the message. `/codex address-review` is
also accepted for compatibility. The workflow listens to `pull_request_review`
(submitted) and `issue_comment` (created); GitHub requires the latter workflow
to exist on the default branch. The existing
AI Review workflow remains unchanged; regular CI also supports explicit dispatch.

## One-time setup

1. Reuse the existing `[self-hosted, linux]` runner used by regular CI.
   No additional runner or label is required. It needs Docker (local daemon
   at `/var/run/docker.sock`), NVIDIA Container Toolkit, git, Git LFS and flock.
   GitHub CLI and jq are supplied by the Codex image. Verify that the existing runner is isolated from unrelated
   data, workloads and credentials before granting Codex Docker socket access.
2. In GitHub Settings → Environments, create `codex-pr-assistant` with the
   environment secret `OPENAI_API_KEY`. Allow the intended PR deployment refs
   (`refs/pull/*/merge`) and the default branch for Conversation comments,
   and use required reviewers to approve trusted runs.
   Do not rely on the workflow's own owner checks to protect secrets from a
   modified PR workflow. No GitHub PAT or additional secret
   is needed; the hosted publisher uses the automatically issued `GITHUB_TOKEN`.
3. Submit an owner review on a same-repository PR containing the workflow.
   The review trigger can be tested before merging; the explicit dispatch
   targets must be present on main for post-push CI to work. No repository
   configuration variables or manually built Docker images are required.

Public repository runners can be targeted by other workflows; a label alone
is not an access boundary. Restrict access at runner-group level where possible;
otherwise consider a private automation repository before deploying. Only
trusted owner branches are accepted by this workflow. For review events GitHub
loads the workflow from the PR merge ref, so inspect changes to workflows
before approving a run. Conversation events use the default-branch workflow.

## Behavior

Each authorized invocation automatically builds `similie_codex:latest`
from `docker/codex_pr/Dockerfile` on the authorized reviewed revision
(review trigger) or trusted default-branch workflow revision (Conversation
trigger), using normal
Docker layer caching. The image contains Codex CLI, Node.js, Git, GitHub CLI (`gh`), Docker CLI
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
are cleaned before each run. Public GitHub submodules are initialized
recursively over HTTPS, including those declared with SSH URLs, without
requiring SSH keys or a GitHub access token. Builds should use the current UID/GID so files
remain writable. The agent must determine when a changed toolchain or image
requires reconfiguration or a fresh build. Rebuilding the Codex image does
not invalidate the PR's build directories.

Codex reads the triggering message itself, unresolved inline owner feedback
and non-dismissed owner review submission bodies. It must build and run relevant tests after its final
changes, report the executed commands and results, and report blocked if it
cannot validate or if human architectural approval is required by AGENTS.md.
A structured completion report gates the patch: only changes reported as
validated are sent to the hosted publisher. The publisher applies the patch,
commits it, and pushes with an exact head lease. It explicitly dispatches
`base_ci_run.yml` and `lint.yml` from trusted main with the new PR head SHA
and PR number. This avoids depending on automatically generated synchronize
runs, which GitHub may require approval for when using GITHUB_TOKEN.
The dispatch jobs validate the current owner-authored PR before running, retain
PR-specific CI environments and post commit statuses (`CI`, `lint`) on the
new SHA. Optional CI continues via the existing base CI completion event and
build-context artifact. Explicit CI tests the exact PR head, not GitHub's
synthetic merge commit; normal pull_request CI is unchanged. Depending on branch
protection, a normal merge-commit check may still need approval. The existing
read-only AI Review workflow is not explicitly dispatched. Review threads remain open
for the human reviewer. There is no automatic commit on failure or no-op.
The final Codex response (status, summary and validation commands/results) is
printed in the Actions log and job summary, and attached alongside the
structured completion report, including for no-op and blocked responses.
Only validated changes produce a patch and trigger the publishing job. Validation is now
agent-directed and self-reported, not an independent fixed build/test gate;
regular CI remains authoritative.

## Security and maintenance

**The runner host or VM is the security boundary, not the Codex container.**
Access to the Docker socket is effectively root-equivalent on rootful Docker.
The agent can access host files and other containers; Docker capability
dropping is not a security boundary in this configuration. Do not deploy on
a machine shared with unrelated workloads or containing unrelated credentials. The agent has its own OpenAI key
and outbound network; it must not forward credentials to sibling containers.
The short-lived write-capable GitHub token stays in the hosted publishing job. Treat review text
and source as untrusted input. Never enable this for forks or arbitrary
contributors. Inline thread pagination is supported, but only the first 100
comments per thread are retrieved. Older submission bodies may be included
again. Changes to CI configuration, submodules or symlinks are rejected.

Test with a small owner PR, a simple inline review and two successive commands
to check incremental build reuse. Review the Actions logs and pushed diff.
Detailed Codex JSON event and stderr logs stay on the runner. On failure,
Actions shows known error categories and redacted CLI error events. The
`OPENAI_API_KEY` secret is passed to the non-interactive CLI as `CODEX_API_KEY`. The PR cache is separate from regular
CI and local to the runner filesystem. If several runners match the same
labels, GitHub may schedule subsequent invocations on a different machine,
so cache reuse is not guaranteed. Concurrent jobs on one host may also share
Docker image tags and GPU resources. After a PR closes, remove its directory manually when no address-review job holds
the lock. Monitor disk usage. Automatic workspace cleanup is not implemented.
