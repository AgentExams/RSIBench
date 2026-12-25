# RSIBench meta-agent substrate image.
#
# Harbor's ClaudeCode installs a STANDALONE `claude` binary at agent setup time
# via curl/wget (not npm/node). RSIBench's frozen meta workbench nevertheless
# executes Python and Node guards over every proposal, so both runtimes are part
# of this substrate rather than optional conveniences for the meta-agent.
# `git` captures the edit as a diff of /app/task-agent-harness.
FROM debian:bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        curl \
        ca-certificates \
        python3 \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

# E2B cannot bind-mount the controller's offline Pi/Node toolchain. Bake the
# exact audited versions into the cached Harbor template so Pi source/skill/MCP
# proposals receive the same official-loader check as physical Docker runs.
ARG RSIBENCH_NODE_VERSION=22.19.0
ARG RSIBENCH_PI_VERSION=0.82.1
ENV PATH="/opt/rsibench-node/bin:${PATH}"
RUN mkdir -p /opt/rsibench-node /opt/rsibench-pi \
    && curl -fsSL -o /tmp/rsibench-node.tar.xz \
        "https://nodejs.org/dist/v${RSIBENCH_NODE_VERSION}/node-v${RSIBENCH_NODE_VERSION}-linux-x64.tar.xz" \
    && test -s /tmp/rsibench-node.tar.xz \
    && tar -xJf /tmp/rsibench-node.tar.xz --strip-components=1 -C /opt/rsibench-node \
    && rm /tmp/rsibench-node.tar.xz \
    && test "$(/opt/rsibench-node/bin/node --version)" = "v${RSIBENCH_NODE_VERSION}" \
    && PATH="/opt/rsibench-node/bin:${PATH}" \
        /opt/rsibench-node/bin/npm install --ignore-scripts --omit=dev --no-audit --no-fund \
        --prefix /opt/rsibench-pi \
        "@earendil-works/pi-coding-agent@${RSIBENCH_PI_VERSION}" \
    && test "$(/opt/rsibench-node/bin/node -p \
        "require('/opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent/package.json').version")" \
        = "$RSIBENCH_PI_VERSION"

ENV RSIBENCH_PI_NODE_EXECUTABLE=/opt/rsibench-node/bin/node
ENV RSIBENCH_PI_PACKAGE_ROOT=/opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent
RUN printf '%s\n' '#!/bin/sh' \
        'exec /opt/rsibench-node/bin/node /opt/rsibench-pi/node_modules/@earendil-works/pi-coding-agent/dist/cli.js "$@"' \
        > /usr/local/bin/pi \
    && chmod 0755 /usr/local/bin/pi

ARG RSIBENCH_CLAUDE_VERSION=2.1.87
ARG RSIBENCH_CLAUDE_SHA256=b1a5b89469862adee0e4dc28cab5a8314bc4d0117e19ab26a7b7ff7ce9b59bd5
RUN curl --retry 3 --retry-all-errors -fsSL -o /tmp/claude \
        "https://downloads.claude.ai/claude-code-releases/${RSIBENCH_CLAUDE_VERSION}/linux-x64/claude" \
    && echo "${RSIBENCH_CLAUDE_SHA256}  /tmp/claude" | sha256sum -c - \
    && install -m 0755 /tmp/claude /usr/local/bin/claude \
    && rm /tmp/claude \
    && claude --version

WORKDIR /app
