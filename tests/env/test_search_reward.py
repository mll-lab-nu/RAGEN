import pytest

from ragen.env.search.reward import SearchRewardFn


@pytest.mark.parametrize("answer", ["Somalia", "South Korea", "Minnesota Vikings", "El Paso County"])
def test_search_fallback_preserves_answers_containing_so(answer):
    scorer = SearchRewardFn()
    extracted = scorer.extract_answer_from_response(answer)
    assert extracted == answer
    reward, metadata = scorer.compute_reward(extracted, answer)
    assert metadata["exact_match"]
    assert reward == 1.0


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("So, Somalia.", "Somalia"),
        ("Therefore South Korea.", "South Korea"),
        ("Thus, Minnesota Vikings.", "Minnesota Vikings"),
        ("Hence, El Paso County.", "El Paso County"),
    ],
)
def test_search_fallback_strips_standalone_connectives(response, expected):
    scorer = SearchRewardFn()
    assert scorer.extract_answer_from_response(response) == expected
