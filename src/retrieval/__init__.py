"""Study 1 filing-local retrieval package (CPU classical baselines + packing)."""

from src.retrieval.classical import (
    BM25Index,
    ClassicalFilingRetriever,
    ExactBypassMatch,
    RetrievalResult,
    TfIdfIndex,
    build_train_idf,
    run_exact_bypass,
    score_b1_repaired_incumbent,
)
from src.retrieval.packing import (
    EvidencePacket,
    PackingStrategy,
    aggregate_unmatched_scores,
    fit_length_calibration_slope,
    pack_evidence,
    rrf_fuse_equal_pool,
)
from src.retrieval.tokenization import (
    char_ngrams,
    estimate_tokens,
    extract_entity_figure_features,
    incumbent_tokens,
    normalized_text,
    repaired_tokens,
    word_ngrams,
)

__all__ = [
    "BM25Index",
    "ClassicalFilingRetriever",
    "EvidencePacket",
    "ExactBypassMatch",
    "PackingStrategy",
    "RetrievalResult",
    "TfIdfIndex",
    "aggregate_unmatched_scores",
    "build_train_idf",
    "char_ngrams",
    "estimate_tokens",
    "extract_entity_figure_features",
    "fit_length_calibration_slope",
    "incumbent_tokens",
    "normalized_text",
    "pack_evidence",
    "repaired_tokens",
    "rrf_fuse_equal_pool",
    "run_exact_bypass",
    "score_b1_repaired_incumbent",
    "word_ngrams",
]
