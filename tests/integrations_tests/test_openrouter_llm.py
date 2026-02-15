"""Testing the openrouter LLM module"""

import os
import pytest
from ragrank.integrations.openrouter import OpenrouterLLM
from ragrank.llm import LLMResult

pytestmark = pytest.mark.openrouter


def test_llm_init() -> None:
    """Test initialization of OpenRouter LLM."""

    model = os.getenv("OPENROUTER_MODEL")
    llm = OpenrouterLLM(model=model)
    assert llm.name == "OpenRouter LLM", "mismatch in LLM name."


def test_generate_text_returns_llmresult() -> None:
    """Test if generate_text method returns an instance of LLMResult."""

    model = os.getenv("OPENROUTER_MODEL")
    llm = OpenrouterLLM(model=model)
    result = llm.generate_text("Test input")
    assert isinstance(
        result, LLMResult
    ), "Expected an LLMResult instance."


def test_generate_returns_llm_result() -> None:
    """Test if generate method returns a list of LLMResult instances."""

    model = os.getenv("OPENROUTER_MODEL")
    llm = OpenrouterLLM(model=model)
    results = llm.generate(["How are you", "I am fine"])
    for result in results:
        assert isinstance(result, LLMResult), (
            f"generate method result :{result}\n"
            "Expected an LLMResult instance."
        )
    assert (
        len(results) == 2
    ), "generate method did not return the expected number of results."
