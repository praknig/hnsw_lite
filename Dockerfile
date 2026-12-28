# syntax=docker/dockerfile:1

FROM debian:bookworm-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY CMakeLists.txt ./
COPY cmake ./cmake
COPY include ./include
COPY src ./src
COPY tools ./tools
COPY python/hnsw_lite_lib/__init__.py ./python/hnsw_lite_lib/__init__.py

RUN cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DHNSW_LITE_BUILD_TESTS=OFF \
        -DHNSW_LITE_BUILD_BENCHMARKS=OFF \
        -DHNSW_LITE_BUILD_EXAMPLES=OFF \
        -DHNSW_LITE_BUILD_PYTHON=OFF \
        -DHNSW_LITE_BUILD_C=OFF \
    && cmake --build build --target hnsw-lite \
    && strip build/hnsw-lite

FROM debian:bookworm-slim AS runtime

RUN useradd --system --uid 10001 --create-home --shell /usr/sbin/nologin hnsw \
    && mkdir -p /data \
    && chown -R hnsw:hnsw /data

COPY --from=builder /src/build/hnsw-lite /usr/local/bin/hnsw-lite

USER hnsw
WORKDIR /data
VOLUME ["/data"]
EXPOSE 8080

ENTRYPOINT ["hnsw-lite"]
# Without HNSW_LITE_API_KEY this serves anyone who can reach the port (--open-access): set the key in production.
CMD ["serve", "/data", "--host", "0.0.0.0", "--port", "8080", "--open-access"]
