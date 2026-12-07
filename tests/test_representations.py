from copy import deepcopy
from pathlib import Path
import numpy as np

from agent_error.data import extract_examples
from agent_error.representations import ComponentCache, components, fingerprint, token_chunks
from test_data import trajectory


class TinyTokenizer:
    def encode(self, text, **kwargs):
        return list(range(len(text.split())))

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def prepare_for_model(self, ids, **kwargs):
        return {"input_ids": [100] + ids + [101], "attention_mask": [1] * (len(ids) + 2)}


def test_chunk_boundaries_cover_every_token_and_empty():
    chunks, weights = token_chunks(TinyTokenizer(), "a b c d e f g", 5)
    assert weights == [3, 3, 1]
    assert [x for chunk in chunks for x in chunk["input_ids"][1:-1]] == list(range(7))
    assert all(len(chunk["input_ids"]) <= 5 for chunk in chunks)
    assert token_chunks(TinyTokenizer(), " \n", 5) == ([], [])


def test_components_causal_allowlist(trajectory):
    examples = extract_examples(trajectory)
    assert "Opened" not in "\n".join(components(examples[1]))
    assert "NOW_NEW_REQUEST" not in "\n".join(components(examples[0]))
    changed = deepcopy(trajectory)
    changed["question"] = changed["ground_truth"] = "SECRET"
    changed["messages"][8]["content"] = "FUTURE_CHANGED"
    changed["step_labels"]["3"] = -1
    assert components(extract_examples(changed)[0]) == components(examples[0])


def test_cache_invalidates_revision_and_preprocessing(tmp_path: Path):
    config = {"revision": "first", "max_length": 5}
    cache = ComponentCache(tmp_path, config)
    cache.put("text", np.array([1, 2]), 4, 2)
    np.testing.assert_array_equal(cache.get("text")[0], [1, 2])
    assert cache.get("different") is None
    cache.close()
    for other in [dict(config, revision="second"), dict(config, max_length=6)]:
        assert fingerprint(config) != fingerprint(other)
        cache = ComponentCache(tmp_path, other)
        assert cache.get("text") is None
        cache.close()
