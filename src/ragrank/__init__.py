"""
LLM and RAG Evaluation Library

For more detailed usage instructions and examples,
please refer to the documentation and README file.
"""

from ragrank._version import __version__

__author__ = "Izam Mohammed"
__all__ = ["evaluate", "__version__"]


def evaluate(*args, **kwargs):
    """
    Evaluate the RAG model.
    """
    from ragrank.evaluation import evaluate as _evaluate

    return _evaluate(*args, **kwargs)
