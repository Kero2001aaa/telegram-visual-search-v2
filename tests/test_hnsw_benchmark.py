import math
import random

import pytest

from models.benchmark_hnsw import normalized_vector, percentile, vector_literal


def test_generated_benchmark_vectors_are_l2_normalized():
    vector = normalized_vector(random.Random(10))
    assert len(vector) == 512
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, rel_tol=1e-6)


def test_vector_literal_uses_pgvector_bracket_format():
    assert vector_literal([0.25, -0.5, 1.0]) == "[0.25,-0.5,1]"


def test_percentile_uses_nearest_rank_and_rejects_empty_input():
    assert percentile([9.0, 1.0, 5.0, 3.0], 0.50) == 3.0
    assert percentile([9.0, 1.0, 5.0, 3.0], 0.95) == 9.0
    with pytest.raises(ValueError):
        percentile([], 0.95)
