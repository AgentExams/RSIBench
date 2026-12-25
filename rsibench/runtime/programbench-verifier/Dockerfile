FROM ubuntu:24.04

USER root
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PROGRAMBENCH_HF_REVISION=de0ddfb637590c7ecb54fa0b5301f6dc7dfbcee5

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl git python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# E2B's supported Docker-in-sandbox setup. Building this layer also starts the
# daemon that E2B snapshots into the verifier template.
RUN curl -fsSL https://get.docker.com | sh \
    && docker run --rm hello-world

# v1.2.4 is the release tag at the pinned commit
# 963063c9271cc40fa179977356782ea4582e0b0c. Installing the immutable PyPI
# artifact avoids making verifier builds depend on GitHub availability.
RUN python3 -m pip install --break-system-packages "programbench==1.2.4"

COPY verify.py /opt/rsibench-programbench/verify.py
COPY verifier_spec.json /opt/rsibench-programbench/verifier_spec.json
COPY test.sh /tests/test.sh
RUN chmod 0755 /tests/test.sh

WORKDIR /workspace
