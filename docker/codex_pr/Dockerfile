# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# AI-GENERATED
# Independent Codex image: no CUDA compiler or SimiLie dependencies.
FROM docker:28-cli AS docker_cli
FROM node:22-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash ca-certificates git git-lfs ripgrep jq gh \
    && rm -rf /var/lib/apt/lists/*
COPY --from=docker_cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker_cli /usr/local/libexec/docker/cli-plugins/docker-buildx /usr/local/libexec/docker/cli-plugins/docker-buildx
ARG CODEX_VERSION=latest
RUN npm install -g "@openai/codex@${CODEX_VERSION}"
