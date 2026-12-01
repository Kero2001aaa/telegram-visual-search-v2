from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import statistics
import time
from typing import Any

import asyncpg

DIMENSIONS = 512


def normalized_vector(rng: random.Random, dimensions: int = DIMENSIONS) -> list[float]:
    values = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
    norm = math.sqrt(sum(value * value for value in values))
    return [value / norm for value in values]


def vector_literal(values: list[float]) -> str:
    return "[" + ",".join(format(value, ".8g") for value in values) + "]"


def percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one observation")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


async def benchmark_size(
    pool: asyncpg.Pool,
    *,
    size: int,
    queries: int,
    k: int,
    seed: int,
    ef_search: int,
) -> dict[str, Any]:
    rng = random.Random(seed + size)
    async with pool.acquire() as connection:
        # Reuse the single benchmark connection across sizes without leaking the
        # previous temporary table or its index into the next measurement.
        await connection.execute("DROP TABLE IF EXISTS pg_temp.tvs_hnsw_benchmark")
        await connection.execute(
            "CREATE TEMP TABLE tvs_hnsw_benchmark (id BIGINT PRIMARY KEY, embedding VECTOR(512)) ON COMMIT PRESERVE ROWS"
        )
        insert_started = time.perf_counter()
        batch_size = 250
        for start in range(1, size + 1, batch_size):
            end = min(size + 1, start + batch_size)
            batch = [
                (asset_id, vector_literal(normalized_vector(rng)))
                for asset_id in range(start, end)
            ]
            await connection.executemany(
                "INSERT INTO tvs_hnsw_benchmark(id,embedding) VALUES($1,$2::vector)",
                batch,
            )
        insert_ms = (time.perf_counter() - insert_started) * 1000

        index_started = time.perf_counter()
        await connection.execute(
            "CREATE INDEX tvs_hnsw_benchmark_idx ON tvs_hnsw_benchmark USING hnsw (embedding vector_cosine_ops) WITH (m=16, ef_construction=64)"
        )
        await connection.execute("ANALYZE tvs_hnsw_benchmark")
        index_build_ms = (time.perf_counter() - index_started) * 1000

        exact_latencies: list[float] = []
        ann_latencies: list[float] = []
        recalls: list[float] = []
        for _ in range(queries):
            query = vector_literal(normalized_vector(rng))
            async with connection.transaction():
                await connection.execute("SET LOCAL enable_indexscan = off")
                await connection.execute("SET LOCAL enable_bitmapscan = off")
                started = time.perf_counter()
                exact_rows = await connection.fetch(
                    "SELECT id FROM tvs_hnsw_benchmark ORDER BY embedding <=> $1::vector LIMIT $2",
                    query, k,
                )
                exact_latencies.append((time.perf_counter() - started) * 1000)
            async with connection.transaction():
                await connection.execute("SET LOCAL enable_indexscan = on")
                await connection.execute("SET LOCAL enable_bitmapscan = on")
                await connection.execute("SET LOCAL enable_seqscan = off")
                await connection.execute(f"SET LOCAL hnsw.ef_search = {int(ef_search)}")
                await connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")
                plan_rows = await connection.fetch(
                    "EXPLAIN (FORMAT JSON) SELECT id FROM tvs_hnsw_benchmark ORDER BY embedding <=> $1::vector LIMIT $2",
                    query, k,
                )
                plan_payload = plan_rows[0][0]
                if isinstance(plan_payload, str):
                    plan_payload = json.loads(plan_payload)
                plan_text = json.dumps(plan_payload)
                if "tvs_hnsw_benchmark_idx" not in plan_text:
                    raise RuntimeError("ANN benchmark query did not use the HNSW index.")
                started = time.perf_counter()
                ann_rows = await connection.fetch(
                    "SELECT id FROM tvs_hnsw_benchmark ORDER BY embedding <=> $1::vector LIMIT $2",
                    query, k,
                )
                ann_latencies.append((time.perf_counter() - started) * 1000)
            exact_ids = {int(row["id"]) for row in exact_rows}
            ann_ids = {int(row["id"]) for row in ann_rows}
            recalls.append(len(exact_ids & ann_ids) / max(1, len(exact_ids)))

        return {
            "candidate_vectors": size,
            "queries": queries,
            "k": k,
            "ef_search": ef_search,
            "insert_ms": round(insert_ms, 3),
            "hnsw_index_build_ms": round(index_build_ms, 3),
            "exact_latency_ms": {
                "p50": round(statistics.median(exact_latencies), 3),
                "p95": round(percentile(exact_latencies, 0.95), 3),
                "mean": round(statistics.mean(exact_latencies), 3),
            },
            "hnsw_latency_ms": {
                "p50": round(statistics.median(ann_latencies), 3),
                "p95": round(percentile(ann_latencies, 0.95), 3),
                "mean": round(statistics.mean(ann_latencies), 3),
            },
            "recall_at_k_vs_exact": round(statistics.mean(recalls), 6),
        }


async def main_async(args: argparse.Namespace) -> None:
    database_url = os.environ.get("TVS_BENCHMARK_DATABASE_URL")
    if not database_url:
        raise SystemExit(
            "Set TVS_BENCHMARK_DATABASE_URL to a disposable PostgreSQL+pgvector database. "
            "This benchmark creates temporary tables and is not intended for production."
        )
    pool = await asyncpg.create_pool(database_url, min_size=1, max_size=1, command_timeout=300)
    try:
        results = []
        for size in args.sizes:
            results.append(await benchmark_size(
                pool, size=size, queries=args.queries, k=args.k,
                seed=args.seed, ef_search=args.ef_search,
            ))
        print(json.dumps({
            "benchmark": "pgvector-hnsw-cosine",
            "dimensions": DIMENSIONS,
            "database": "disposable PostgreSQL+pgvector (temporary table only)",
            "results": results,
        }, indent=2))
    finally:
        await pool.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure pgvector HNSW latency and recall against exact cosine search."
    )
    parser.add_argument("--sizes", default="1000,10000,50000",
                        help="Comma-separated candidate-vector counts.")
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--ef-search", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    try:
        args.sizes = [int(value) for value in args.sizes.split(",")]
    except ValueError as error:
        raise SystemExit("--sizes must be comma-separated positive integers") from error
    if not args.sizes or any(value <= 0 for value in args.sizes):
        raise SystemExit("--sizes must contain positive integers")
    if args.queries < 1 or args.k < 1 or args.ef_search < 1:
        raise SystemExit("--queries, --k and --ef-search must be positive")
    return args


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
