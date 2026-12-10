# Codex PR assistant (experimental)

Opt-in repair of human review feedback on owner-authored, same-repository PRs
targeting main. Submit a normal GitHub review, then post exactly
`/codex fix-review` in the PR Conversation. The existing AI Review workflow and
normal CI are unchanged.

## Runner setup

- Use a separate, disposable/dedicated Linux GPU host or VM with Docker, NVIDIA
  Container Toolkit, git, Git LFS, gh, jq and flock. Register exactly one
  self-hosted runner with label `codex-pr`. Never use a workstation or a host
  containing unrelated secrets. Public repository runners can be targeted by
  other workflows; a label alone is not an access boundary. Restrict runner
  access at the organization/runner-group level where possible; otherwise
  consider moving the agent runner to a private automation repository before
  enabling this feature. Only trusted owner branches are accepted by this workflow.
- On the dedicated host, build the existing CUDA environment from a reviewed
  revision of `docker/similie_env`. Derive a local image containing the Codex CLI
  and Node.js (pin the CLI version and base images in production). Example
  Dockerfile, after building/tagging the trusted base as `similie_env:codex-base`:

  ```dockerfile
  FROM node:22-bookworm AS cli
  RUN npm install -g @openai/codex
  FROM similie_env:codex-base
  COPY --from=cli /usr/local/bin/node /usr/local/bin/node
  COPY --from=cli /usr/local/lib/node_modules/@openai/codex /opt/codex
  RUN ln -s /opt/codex/bin/codex.js /usr/local/bin/codex
  ```

  Build as `similie_codex:local`. Verify `codex --version`, GPU visibility,
  CMake, and the nvcc wrapper in the image. Keep the image locally trusted;
  the workflow never builds a Dockerfile from the PR.
- Create GitHub environment `codex-pr-assistant` with required reviewer(s) where
  available, and restrict deployments to the default branch. Add an
  environment-scoped `OPENAI_API_KEY` with a dedicated project and budget.
- Set repository variable `CODEX_CUDA_IMAGE=similie_codex:local` (or an immutable
  local image ID), and finally `CODEX_PR_ENABLED=true`. The latter is an explicit
  opt-in; before setting it, assess the public-repository runner risks.
- Optionally set a repository secret `CODEX_PUSH_TOKEN` to a fine-grained token
  limited to contents write on this repository. This token is used only by the
  GitHub-hosted publishing job, never passed to Codex. With the default
  GITHUB_TOKEN, push-triggered CI may not run automatically; PR-triggered CI may
  require approval. Prefer a short-lived GitHub App token for production.

## Behavior

The hosted authorization job pins the PR head; the GPU job collects unresolved
inline owner feedback and non-dismissed owner review submission bodies. It
keeps one source and build tree per PR and immutable Docker image ID under
`$RUNNER_WORKSPACE/codex-pr/`. The source is reset to the latest authorized
revision while CMake objects are kept. Changing the image ID creates a fresh
cache. Codex edits, compiles, tests and iterates in a GPU-enabled container;
the runner then invokes CUDA build and CTest itself in a separate container
with network disabled. Only a validated patch goes to a GitHub-hosted job,
which commits and pushes with an exact head lease. Review threads remain open
for the human reviewer. There is no automatic commit on failure or no-op.

The agent uses unrestricted execution *inside* Docker so compilation and
GPU tooling work without interactive sandbox approvals. Docker is not a
perfect security boundary, especially with GPU devices. The agent has its
OpenAI key and outbound network; don't expose unrelated credentials or host
mounts. Cached build objects are writable by the agent, so the validation
is not a security attestation; retain independent regular CI. Treat review
text and source as untrusted input. Never enable this for forks or arbitrary
contributors. Inline thread pagination is supported, but only the first 100
comments per thread are retrieved. Older submission bodies may be included
again. PRs changing submodule revisions, CI configuration or symlinks cannot
be repaired by this initial workflow.

## Maintenance and first test

The workflow must be merged into main before issue comments can trigger it.
Test with a small owner PR, a simple inline review, and two successive commands
to check incremental build reuse. Review the Actions logs and pushed diff.
Codex logs stay on the runner (they can contain code and review content).
The runner's cache is intentionally not shared with existing CI. After a PR
closes, remove its directory manually while no repair job holds the lock.
Monitor disk usage and prune obsolete image-specific directories. No automatic
cleanup or OpenMP validation is implemented in this initial version.
