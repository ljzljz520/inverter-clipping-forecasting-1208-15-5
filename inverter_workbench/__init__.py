"""Inverter clipping-label prediction workbench (pure standard library).

Public entry points for the dispatch-curtailment event verification desk:

* :func:`inverter_workbench.dispatch.verify_cases` -- one mixed batch over
  notified dispatch windows and natural saturated/cloud windows;
* :func:`inverter_workbench.dispatch.review_case` -- single-station reference;
* :func:`inverter_workbench.dispatch.reverse_recompute` -- exact reverse
  recomputation of the eligible 件号 list from the difference ledger;
* :func:`inverter_workbench.sealed.build_sealed_package` -- the deterministic
  48-sample sealed validation pack;
* :func:`inverter_workbench.sealed.run_verification_benchmark` -- the
  4-core / 800,000-period performance line.
"""

__version__ = "0.2.0"

from .dispatch import (
    BATCH_VS_SINGLE_ENERGY_TOL_KWH,
    CLAIM_FORMULA,
    adjudicate,
    build_unclipped_model,
    compute_case_ledger,
    render_board,
    render_case_screen,
    render_drill,
    reverse_recompute,
    review_case,
    verify_cases,
    verify_sealed_package,
    verification_summary,
)
from .sealed import (
    BULK_LIMIT_S,
    BULK_PERIOD_COUNT,
    BULK_WORKERS,
    SEALED_COUNT,
    build_sealed_package,
    load_sealed_package,
    run_acceptance_gate,
    run_verification_benchmark,
)

__all__ = [
    "__version__",
    "BATCH_VS_SINGLE_ENERGY_TOL_KWH",
    "BULK_LIMIT_S",
    "BULK_PERIOD_COUNT",
    "BULK_WORKERS",
    "CLAIM_FORMULA",
    "SEALED_COUNT",
    "adjudicate",
    "build_sealed_package",
    "build_unclipped_model",
    "compute_case_ledger",
    "load_sealed_package",
    "render_board",
    "render_case_screen",
    "render_drill",
    "reverse_recompute",
    "review_case",
    "run_acceptance_gate",
    "run_verification_benchmark",
    "verify_cases",
    "verify_sealed_package",
    "verification_summary",
]
