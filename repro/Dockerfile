# SPDX-License-Identifier: Apache-2.0
#
# Reproducible Ubuntu 24.04 environment for the Sieve threshold ML-DSA artifact.
# Includes GCC 13.3, Clang 18, CMake 3.28, Python 3.12, Ninja, TeX Live
# (latexmk, tabularray, pgfplots), poppler-utils (pdfinfo), taskset, GNU time,
# and SHA-256-verified Go 1.26.11.
#
# Build:
#   docker build -f repro/Dockerfile -t sieve-artifact .
#
# Run smoke validation (10 min):
#   docker run --rm --cpuset-cpus=0-3 sieve-artifact ./scripts/reproduce.sh --smoke
#
# Run quick evaluation (< 1 h on 8 physical cores):
#   docker run --rm --cpuset-cpus=0-7 -v "$(pwd)/results:/work/results" \
#       sieve-artifact ./scripts/reproduce.sh --quick

FROM ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b

ARG DEBIAN_FRONTEND=noninteractive
ARG INSTALL_AARCH64=0
ARG GO_VERSION=1.26.11
ARG GO_AMD64_SHA256=9849f4e04ee35303714e34fbc3ac8ab44ea3e448a95aa182f91e3b9b79c710ec
ARG GO_ARM64_SHA256=6c2f29b458b5add0835f18b776f69c8881a6d88428f1484a6da55755e620757e

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc-13 \
        g++-13 \
        clang-18 \
        cmake \
        ninja-build \
        python3 \
        git \
        curl \
        ca-certificates \
        util-linux \
        time \
        poppler-utils \
        latexmk \
        texlive-latex-recommended \
        texlive-latex-extra \
        texlive-pictures \
        texlive-fonts-recommended \
    && if [ "${INSTALL_AARCH64}" = "1" ]; then \
        apt-get install -y --no-install-recommends \
            gcc-aarch64-linux-gnu \
            libc6-dev-arm64-cross \
            qemu-user-static; \
    fi \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    arch="$(uname -m)"; \
    case "${arch}" in \
        x86_64|amd64) goarch="amd64"; gosha="${GO_AMD64_SHA256}" ;; \
        aarch64|arm64) goarch="arm64"; gosha="${GO_ARM64_SHA256}" ;; \
        *) echo "Unsupported architecture: ${arch}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-${goarch}.tar.gz" -o /opt/go.tar.gz; \
    echo "${gosha}  /opt/go.tar.gz" | sha256sum -c -; \
    tar -C /usr/local -xzf /opt/go.tar.gz; \
    rm -f /opt/go.tar.gz

ENV PATH="/usr/local/go/bin:${PATH}" \
    GOTOOLCHAIN=local \
    TZ=UTC

WORKDIR /work
COPY . /work

# Pre-fetch and compile external baselines during image build so container runs
# work offline without network access.
RUN ./baselines/fetch.sh && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSIEVE_BENCH_SWITCHES=ON && cmake --build build

CMD ["./scripts/reproduce.sh", "--smoke"]
