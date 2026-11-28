import importlib.util
import math
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "models" / "evaluate.py"
spec = importlib.util.spec_from_file_location("retrieval_evaluate", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_average_precision_uses_rank_positions_and_relevant_denominator():
    assert math.isclose(module.average_precision(["a", "x", "b", "c"], {"a", "b"}, 4), 5 / 6)


def test_ndcg_is_one_for_ideal_ranking():
    assert module.ndcg(["a", "b", "c"], {"a", "b"}, 3) == 1.0


def test_ndcg_rewards_relevant_items_at_higher_ranks():
    ideal = module.ndcg(["a", "b", "x"], {"a", "b"}, 3)
    reversed_rank = module.ndcg(["x", "b", "a"], {"a", "b"}, 3)
    assert ideal > reversed_rank


def test_empty_relevance_is_zero_not_nan():
    assert module.average_precision(["a"], set(), 10) == 0.0
    assert module.ndcg(["a"], set(), 10) == 0.0
