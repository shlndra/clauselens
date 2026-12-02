"""ClauseLens: NLP-first contract and policy analyzer with minimal bounded GenAI."""

from clauselens.pipeline import ClauseLensPipeline
from clauselens.schemas import DocumentAnalysisReport, DocumentComparisonReport

__all__ = [
    "ClauseLensPipeline",
    "DocumentAnalysisReport",
    "DocumentComparisonReport",
]
__version__ = "0.1.0"
