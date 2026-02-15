"""Testing the openai LLM module"""

import os
import pytest
from ragrank.integrations.openai import OpenaiLLM
from ragrank.llm import LLMResult

pytestmark = pytest.mark.openai


def test_llm_init() -> None:
    """Test initialization of OpenAI LLM."""

    model = os.getenv("OPENAI_MODEL")
    openai_llm = OpenaiLLM(model=model)
    assert openai_llm.name == "OpenAI LLM", "mismatch in LLM name."


def test_generate_text_returns_llmresult() -> None:
    """Test if generate_text method returns an instance of LLMResult."""

    model = os.getenv("OPENAI_MODEL")
    openai_llm = OpenaiLLM(model=model)
    result = openai_llm.generate_text("Test input")
    assert isinstance(
        result, LLMResult
    ), "Expected an LLMResult instance."


def test_generate_returns_llm_result() -> None:
    """Test if generate method returns a list of LLMResult instances."""

    model = os.getenv("OPENAI_MODEL")
    openai_llm = OpenaiLLM(model=model)
    results = openai_llm.generate(["How are you", "I am fine"])
    for result in results:
        assert isinstance(result, LLMResult), (
            f"generate method result :{result}\n"
            "Expected an LLMResult instance."
        )
    assert (
        len(results) == 2
    ), "generate method did not return the expected number of results."
