FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS build
# Debian only keeps the last version of each package: one written here would stop the build some day.
# hadolint ignore=DL3008
RUN apt-get update && apt-get install --yes --no-install-recommends cmake g++ ninja-build && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# The dependencies go first, because they change less than the code.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --extra cpu --no-install-project
COPY CMakeLists.txt LICENSE README.md ./
COPY cmake cmake
COPY cpp cpp
COPY src src
RUN uv sync --locked --no-default-groups --extra cpu --no-editable

FROM python:3.12-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
# Nothing is installed from here on, and the pip of the base image has known faults.
RUN pip uninstall --yes --root-user-action ignore pip && useradd --uid 10001 --create-home swarmops
COPY --from=build /app/.venv /app/.venv
USER 10001:10001
WORKDIR /home/swarmops
ENV PATH=/app/.venv/bin:$PATH
# It runs an order and ends: there is no service to watch.
HEALTHCHECK NONE
ENTRYPOINT ["swarmops"]
CMD ["demo"]
