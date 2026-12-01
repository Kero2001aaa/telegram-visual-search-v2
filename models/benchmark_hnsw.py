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
DEFAULT_KS = (1, 5, 10, 20)
DEFAULT_EF_SEARCHES = (40, 100, 200, 400, 800)
DEFAULT_INDEX_CONFIGS = ((16, 64), (32, 200))


def normalized_vector(rng: random.Random, dimensions: int = DIMENSIONS) -> list[float]:
    values = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0:
        raise ValueError("Cannot normalize a zero-length vector.")
    return [value / norm for value in values]


def vector_literal(values: list[float]) -> str:
    if not values or any(not math.isfinite(float(value)) for value in values):
        raise ValueError("A pgvector literal requires finite, non-empty values.")
    return "[" + ",".join(format(value, ".8g") for value in values) + "]"


def percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one observation")
    if not 0.0 < probability <= 1.0:
        raise ValueError("probability must be in (0, 1]")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(probability * len(ordered)) - 1))
    return ordered[index]


def parse_positive_int_list(value: str, option: str) -> list[int]:
    try:
        parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{option} must be comma-separated positive integers") from error
    if not parsed or any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError(f"{option} must contain positive integers")
    if len(parsed) != len(set(parsed)):
        raise argparse.ArgumentTypeError(f"{option} must not contain duplicates")
    return parsed


def parse_index_config_list(value: str) -> list[tuple[int, int]]:
    configs: list[tuple[int, int]] = []
    try:
        for item in value.split(","):
            parts = item.strip().split(":")
            if len(parts) != 2:
                raise ValueError
            m, ef_construction = map(int, parts)
            if not 2 <= m <= 100 or not 2 * m <= ef_construction <= 1000:
                raise ValueError
            configs.append((m, ef_construction))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "index configs must use M:EF_CONSTRUCTION pairs; 2<=M<=100 and 2*M<=EF_CONSTRUCTION<=1000"
        ) from error
    if not configs or len(configs) != len(set(configs)):
        raise argparse.ArgumentTypeError("index configs must be non-empty and unique")
    return configs


def latency_summary(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(statistics.median(values), 3),
        "p95": round(percentile(values, 0.95), 3),
        "mean": round(statistics.mean(values), 3),
    }


async def benchmark_size(
    pool: asyncpg.Pool,
    *,
    size: int,
    queries: int,
    ks: list[int],
    ef_searches: list[int],
    index_configs: list[tuple[int, int]],
    seed: int,
) -> dict[str, Any]:
    if size < max(ks):
        raise ValueError("Every k must be <= candidate-vector count.")
    rng = random.Random(seed + size)
    exact_latencies = {k: [] for k in ks}
    query_data: list[tuple[str, dict[int, list[int]]]] = []

    async with pool.acquire() as connection:
        await connection.execute("DROP TABLE IF EXISTS pg_temp.tvs_hnsw_benchmark")
        await connection.execute(
            "CREATE TEMP TABLE tvs_hnsw_benchmark (id BIGINT PRIMARY KEY, embedding VECTOR(512)) ON COMMIT PRESERVE ROWS"
        )
        insert_started = time.perf_counter()
        for start in range(1, size + 1, 250):
            end = min(size + 1, start + 250)
            batch = [
                (asset_id, vector_literal(normalized_vector(rng)))
                for asset_id in range(start, end)
            ]
            await connection.executemany(
                "INSERT INTO tvs_hnsw_benchmark(id,embedding) VALUES($1,$2::vector)", batch
            )
        insert_ms = (time.perf_counter() - insert_started) * 1000

        query_vectors = [vector_literal(normalized_vector(rng)) for _ in range(queries)]
        # Compute exact ground truth once. All HNSW configurations are compared
        # against exactly the same query vectors and candidate corpus.
        for query in query_vectors:
            exact_by_k: dict[int, list[int]] = {}
            for k in ks:
                async with connection.transaction():
                    await connection.execute("SET LOCAL enable_indexscan = off")
                    await connection.execute("SET LOCAL enable_bitmapscan = off")
                    await connection.execute("SET LOCAL enable_seqscan = on")
                    started = time.perf_counter()
                    rows = await connection.fetch(
                        "SELECT id FROM tvs_hnsw_benchmark ORDER BY embedding <=> $1::vector LIMIT $2",
                        query, k,
                    )
                    exact_latencies[k].append((time.perf_counter() - started) * 1000)
                exact_by_k[k] = [int(row["id"]) for row in rows]
            query_data.append((query, exact_by_k))

        config_results = []
        for m, ef_construction in index_configs:
            await connection.execute("DROP INDEX IF EXISTS tvs_hnsw_benchmark_idx")
            index_started = time.perf_counter()
            await connection.execute(
                "CREATE INDEX tvs_hnsw_benchmark_idx ON tvs_hnsw_benchmark USING hnsw "
                f"(embedding vector_cosine_ops) WITH (m={int(m)}, ef_construction={int(ef_construction)})"
            )
            await connection.execute("ANALYZE tvs_hnsw_benchmark")
            index_build_ms = (time.perf_counter() - index_started) * 1000

            ann_latencies = {(k, ef): [] for k in ks for ef in ef_searches}
            recalls = {(k, ef): [] for k in ks for ef in ef_searches}
            verified_plans: set[tuple[int, int]] = set()

            for query, exact_by_k in query_data:
                for ef in ef_searches:
                    for k in ks:
                        async with connection.transaction():
                            await connection.execute("SET LOCAL enable_indexscan = on")
                            await connection.execute("SET LOCAL enable_bitmapscan = off")
                            await connection.execute("SET LOCAL enable_seqscan = off")
                            await connection.execute(f"SET LOCAL hnsw.ef_search = {int(ef)}")
                            await connection.execute("SET LOCAL hnsw.iterative_scan = strict_order")
                            plan_key = (k, ef)
                            if plan_key not in verified_plans:
                                plan_rows = await connection.fetch(
                                    "EXPLAIN (FORMAT JSON) SELECT id FROM tvs_hnsw_benchmark "
                                    "ORDER BY embedding <=> $1::vector LIMIT $2", query, k
                                )
                                plan = plan_rows[0][0]
                                if isinstance(plan, str):
                                    plan = json.loads(plan)
                                if "tvs_hnsw_benchmark_idx" not in json.dumps(plan):
                                    raise RuntimeError(
                                        f"HNSW index not used for m={m}, ef_construction={ef_construction}, "
                                        f"k={k}, ef_search={ef}."
                                    )
                                verified_plans.add(plan_key)
                            started = time.perf_counter()
                            ann_rows = await connection.fetch(
                                "SELECT id FROM tvs_hnsw_benchmark ORDER BY embedding <=> $1::vector LIMIT $2",
                                query, k,
                            )
                            ann_latencies[plan_key].append((time.perf_counter() - started) * 1000)
                        exact_ids = set(exact_by_k[k])
                        ann_ids = {int(row["id"]) for row in ann_rows}
                        recalls[plan_key].append(len(exact_ids & ann_ids) / max(1, len(exact_ids)))

            measurements = []
            for k in ks:
                for ef in ef_searches:
                    key = (k, ef)
                    measurements.append({
                        "k": k,
                        "ef_search": ef,
                        "exact_latency_ms": latency_summary(exact_latencies[k]),
                        "hnsw_latency_ms": latency_summary(ann_latencies[key]),
                        "recall_at_k_vs_exact": round(statistics.mean(recalls[key]), 6),
                        "queries": queries,
                        "hnsw_plan_verified": key in verified_plans,
                    })
            config_results.append({
                "index": {"method": "hnsw", "m": m, "ef_construction": ef_construction,
                          "operator": "vector_cosine_ops"},
                "index_build_ms": round(index_build_ms, 3),
                "measurements": measurements,
            })

    return {
        "candidate_vectors": size,
        "dimensions": DIMENSIONS,
        "queries": queries,
        "insert_ms": round(insert_ms, 3),
        "index_configurations": config_results,
    }


async def main_async(args: argparse.Namespace) -> None:
    database_url = os.environ.get("TVS_BENCHMARK_DATABASE_URL")
    if not database_url:
        raise SystemExit(
            "Set TVS_BENCHMARK_DATABASE_URL to a disposable PostgreSQL+pgvector database. "
            "This benchmark creates temporary tables and is not intended for production."
        )
    pool = await asyncpg.create_pool(database_url, min_size=1, max_size=1, command_timeout=600)
    try:
        results = []
        for size in args.sizes:
            results.append(await benchmark_size(
                pool, size=size, queries=args.queries, ks=args.ks,
                ef_searches=args.ef_searches, index_configs=args.index_configs, seed=args.seed,
            ))
        print(json.dumps({
            "benchmark": "pgvector-hnsw-cosine",
            "dimensions": DIMENSIONS,
            "database": "disposable PostgreSQL+pgvector (temporary table only)",
            "seed": args.seed,
            "query_count_per_size": args.queries,
            "k_values": args.ks,
            "ef_search_values": args.ef_searches,
            "index_configurations": [
                {"m": m, "ef_construction": efc} for m, efc in args.index_configs
            ],
            "recall_definition": "intersection(HNSW top-k, exact cosine top-k) / exact top-k count",
            "results": results,
        }, indent=2))
    finally:
        await pool.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure pgvector HNSW latency and Recall@K against exact cosine search across index configurations."
    )
    parser.add_argument("--sizes", type=lambda v: parse_positive_int_list(v, "--sizes"),
                        default=[1000, 10000, 50000])
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--ks", type=lambda v: parse_positive_int_list(v, "--ks"),
                        default=list(DEFAULT_KS))
    parser.add_argument("--ef-searches", type=lambda v: parse_positive_int_list(v, "--ef-searches"),
                        default=list(DEFAULT_EF_SEARCHES))
    parser.add_argument("--index-configs", type=parse_index_config_list,
                        default=list(DEFAULT_INDEX_CONFIGS),
                        help="Comma-separated HNSW index settings M:EF_CONSTRUCTION.")
    parser.add_argument("--k", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--ef-search", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.k is not None:
        if args.k < 1:
            raise SystemExit("--k must be positive")
        args.ks = [args.k]
    if args.ef_search is not None:
        if args.ef_search < 1:
            raise SystemExit("--ef-search must be positive")
        args.ef_searches = [args.ef_search]
    if args.queries < 1:
        raise SystemExit("--queries must be positive")
    if max(args.ks) > min(args.sizes):
        raise SystemExit("Every k must be <= the smallest benchmark size")
    if min(args.ef_searches) < max(args.ks):
        raise SystemExit("Every ef_search must be >= max(k)")
    return args


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
