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
- Build two independent images on the dedicated host, from a reviewed revision
  (run from the repository root):
  
  ```bash
  docker build --build-arg BACKEND=cuda -t similie_env:codex-base docker/similie_env
  docker build -t similie_codex:local docker/codex_pr
  ```

  The first is the existing CUDA environment and can be reused as-is. The
  second contains only Node.js, Codex CLI, Git, Docker CLI and the
  `similie-run` helper. Pin `CODEX_VERSION` and the base image digests for
  reproducible production builds. Verify Codex CLI and Docker CLI availability,
  and GPU access with `docker run --rm --gpus all similie_env:codex-base nvidia-smi`.
  Both images must exist locally; the workflow never builds a Dockerfile from
  the PR. The runner must use the local Docker daemon at
  `/var/run/docker.sock`. The socket is mounted in the agent, not the build
  containers. This is Docker-outside-of-Docker: sibling containers on the same
  daemon, not a second nested daemon.
- Create GitHub environment `codex-pr-assistant` with required reviewer(s) where
  available, and restrict deployments to the default branch. Add an
  environment-scoped `OPENAI_API_KEY` with a dedicated project and budget.
- Set repository variables `CODEX_AGENT_IMAGE=similie_codex:local` and
  `CODEX_CUDA_IMAGE=similie_env:codex-base` (or immutable local image IDs).
  Defaults are `similie_codex:local` and `similie_env:latest`, respectively.
  Finally set `CODEX_PR_ENABLED=true`. The latter is an explicit
  opt-in; before setting it, assess the public-repository runner risks.
- Optionally set a repository secret `CODEX_PUSH_TOKEN` to a fine-grained token
  limited to contents write on this repository. This token is used only by the
  GitHub-hosted publishing job, never passed to Codex. With the default
  GITHUB_TOKEN, push-triggered CI may not run automatically; PR-triggered CI may
  require approval. Prefer a short-lived GitHub App token for production.

## Behavior

The hosted authorization job pins the PR head; the GPU job collects unresolved
inline owner feedback and non-dismissed owner review submission bodies. It
keeps one source and build tree per PR and immutable **SimiLie build image** ID under
`$RUNNER_WORKSPACE/codex-pr/`. The source is reset to the latest authorized
revision while CMake objects are kept. Changing the image ID creates a fresh
cache; updating only the Codex image does not invalidate it. Codex edits in
its own lightweight container and executes build/test commands through
`similie-run`, which launches a GPU-enabled SimiLie sibling container with
network disabled and the same persistent source/build paths. The Docker bind
source is the real runner path (not the agent's /work alias). The runner then
invokes CUDA build and CTest itself using the same helper and image ID. Only a validated patch goes to a GitHub-hosted job,
which commits and pushes with an exact head lease. Review threads remain open
for the human reviewer. There is no automatic commit on failure or no-op.

**Security boundary: the dedicated VM, not the Codex container.** Access
to the Docker daemon socket effectively gives Codex control of that daemon
and (with rootful Docker) root-equivalent access to its host. The helper is
a convenience, not an access-control mechanism; the agent can call Docker
directly. The runner's files, other containers and even read credentials on
the host may consequently be accessible. Never run this on a shared or
credential-bearing machine. Use a disposable isolated VM with no unrelated
workloads, restrict network access where feasible and keep the write token
on the separate hosted publisher. The agent has its own OpenAI key and outbound
network. Sibling build containers receive no credentials or Docker socket by
default. Cached build objects are writable by the agent, so validation is not a
security attestation; retain independent regular CI. Treat review text and
source as untrusted input. Never enable this for forks or arbitrary contributors. Inline thread pagination is supported, but only the first 100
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
