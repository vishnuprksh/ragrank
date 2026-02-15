
import os
import pytest
from ragrank.llm import default_llm
from ragrank.integrations.openrouter import OpenrouterLLM
from ragrank.integrations.openai import OpenaiLLM

def test_default_llm_openrouter():
    # Only OpenRouter
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]
    os.environ["OPENROUTER_API_KEY"] = "fake_key"
    os.environ["OPENROUTER_MODEL"] = "test_model"

    llm = default_llm()
    assert isinstance(llm, OpenrouterLLM)
    assert llm.model == "test_model"

def test_default_llm_openai():
    # Only OpenAI
    if "OPENROUTER_API_KEY" in os.environ:
        del os.environ["OPENROUTER_API_KEY"]
    os.environ["OPENAI_API_KEY"] = "fake_key"
    os.environ["OPENAI_MODEL"] = "test_model"

    llm = default_llm()
    assert isinstance(llm, OpenaiLLM)
    assert llm.model == "test_model"

