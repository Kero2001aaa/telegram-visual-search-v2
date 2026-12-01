import argparse
import math
import random
import sys

import pytest

from models.benchmark_hnsw import (
    DEFAULT_EF_SEARCHES, DEFAULT_INDEX_CONFIGS, DEFAULT_KS, normalized_vector,
    parse_args, parse_index_config_list, parse_positive_int_list, percentile, vector_literal,
)


def test_generated_benchmark_vectors_are_l2_normalized():
    vector = normalized_vector(random.Random(10))
    assert len(vector) == 512
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, rel_tol=1e-6)


def test_vector_literal_uses_pgvector_bracket_format():
    assert vector_literal([0.25, -0.5, 1.0]) == "[0.25,-0.5,1]"


def test_percentile_uses_nearest_rank_and_validates_input():
    assert percentile([9.0, 1.0, 5.0, 3.0], 0.50) == 3.0
    assert percentile([9.0, 1.0, 5.0, 3.0], 0.95) == 9.0
    with pytest.raises(ValueError):
        percentile([], 0.95)
    with pytest.raises(ValueError):
        percentile([1.0], 0.0)


def test_positive_integer_parser_rejects_duplicates_and_invalid_values():
    assert parse_positive_int_list("1, 5,10", "--ks") == [1, 5, 10]
    for value in ("1,1", "1,0", "x,2", ""):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_positive_int_list(value, "--ks")


def test_index_config_parser_checks_m_and_construction_bounds():
    assert parse_index_config_list("16:64,32:200") == [(16, 64), (32, 200)]
    for value in ("16:31", "1:64", "16:64,16:64", "16:x"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_index_config_list(value)


def test_parse_args_defaults_to_multi_k_ef_and_index_config_sweeps(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark_hnsw.py"])
    args = parse_args()
    assert args.ks == list(DEFAULT_KS)
    assert args.ef_searches == list(DEFAULT_EF_SEARCHES)
    assert args.index_configs == list(DEFAULT_INDEX_CONFIGS)
    assert args.sizes == [1000, 10000, 50000]


def test_legacy_single_value_flags_still_work(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["benchmark_hnsw.py", "--sizes", "1000,10000", "--k", "5", "--ef-search", "80",
         "--index-configs", "16:64"],
    )
    args = parse_args()
    assert args.ks == [5]
    assert args.ef_searches == [80]
    assert args.index_configs == [(16, 64)]


def test_parse_args_rejects_ef_search_smaller_than_k(monkeypatch):
    monkeypatch.setattr(
        sys, "argv",
        ["benchmark_hnsw.py", "--sizes", "1000", "--ks", "1,5,10", "--ef-searches", "5,20"],
    )
    with pytest.raises(SystemExit):
        parse_args()
