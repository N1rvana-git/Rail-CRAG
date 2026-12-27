"""Command line entry point for Rail-CRAG.

Examples
--------
    python -m src.main ingest --file data/railway_standard_guide.md
    python -m src.main ingest --glob "data/**/*.md" --reset
    python -m src.main chat --query "高铁最小曲线半径是多少？"
    python -m src.main stats
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .components.answer_policy import official_source_payloads
from .config import Settings, SettingsError, load_settings
from .graph.builder import build_crag_graph
from .ingestion.pipeline import (
    Ingestor,
    StandardCorpusIngestor,
    find_corpus_sources,
    find_ignored_hidden_supported_inputs,
    find_source_files,
)
from .rag.reranker import build_reranker
from .rag.retriever import HybridRetriever
from .rag.store import IndexMismatchError, get_store, reset_store
from .utils.logging_utils import configure_stdio, setup_logging


def _build_store(settings: Settings, reset: bool = False) -> Any:
    """Open the knowledge store, optionally recreating the collection.

    Args:
        settings: Runtime settings.
        reset: Whether to drop the existing collection first.

    Returns:
        Any: Ready-to-use tiered store.
    """
    if reset:
        # A legacy-schema store cannot be opened for normal access, so reset
        # must remove persisted collections/manifest before constructing it.
        reset_store(settings)
    return get_store(settings)


def _report_ingest_outcomes(
    outcomes: list[Any], failures: list[dict[str, Any]]
) -> tuple[int, bool]:
    """Print per-source outcomes/failures and return ``(chunks, all_ok)``."""
    total = 0
    for outcome in outcomes:
        if not outcome.ok:
            print(
                f"FAIL {outcome.source}: {outcome.error or 'not committed'}",
                file=sys.stderr,
            )
        else:
            print(f"OK   {outcome.source}: {outcome.chunks} chunks")
            total += outcome.chunks
    for failure in failures:
        if not any(
            str(failure.get("reason") or "") in str(outcome.error or "")
            for outcome in outcomes
        ):
            print(
                f"FAIL {failure.get('source_file')}: {failure.get('reason')}",
                file=sys.stderr,
            )
    all_ok = (
        bool(outcomes)
        and all(outcome.ok for outcome in outcomes)
        and not failures
    )
    return total, all_ok


def _run_ingest(args: argparse.Namespace) -> int:
    """Preflight all inputs before any reset, then commit one transaction.

    Empty/missing/bad-encoding/zero-chunk/option/prune/mixed-format failures
    return before ``--reset`` can delete the old index.  Once the destructive
    reset has started, an embedding or write failure can leave the old index
    unavailable; callers must treat explicit reset as maintenance, not as an
    every-failure backup boundary.
    """
    logger = setup_logging(name="rail-crag.ingest")
    settings = load_settings(require_keys=False)
    version = args.corpus_version or settings.corpus_version
    corpus_dir = None
    unscanned_supported: list[str] = []
    ignored_hidden: list[str] = []
    if args.corpus:
        if not settings.corpus_dir:
            print("CORPUS_DIR is not set; cannot use --corpus.", file=sys.stderr)
            return 1
        corpus_dir = settings.corpus_dir
        # The default --corpus walk stays visible-only and shared with
        # StandardCorpusIngestor.ingest_directory.  Remember supported PDFs
        # outside that Markdown snapshot so a destructive prune can refuse.
        sources, unscanned_supported = find_corpus_sources(corpus_dir)
    else:
        sources = [args.file] if args.file else find_source_files(args.glob or "")

    markdown_sources = [
        path for path in sources if Path(path).suffix.lower() in (".md", ".markdown")
    ]
    pdf_sources = [path for path in sources if Path(path).suffix.lower() == ".pdf"]
    unsupported_sources = [
        path for path in sources if path not in set(markdown_sources + pdf_sources)
    ]
    if unsupported_sources:
        print(
            "Unsupported input file type; use .md/.markdown or .pdf: "
            + ", ".join(Path(path).name for path in unsupported_sources[:5]),
            file=sys.stderr,
        )
        return 1
    prune_missing = bool(getattr(args, "prune_missing", False))
    if prune_missing and not args.corpus:
        print(
            "--prune-missing is only valid with --corpus (an explicit CORPUS_DIR "
            "snapshot); single-file and --glob ingest never prune other sources.",
            file=sys.stderr,
        )
        return 1
    if prune_missing:
        # glob.glob's default walk ignores dot-prefixed files/directories.  A
        # refused prune must therefore inspect hidden supported inputs (and
        # deliberately uninspected hidden dependency/cache trees) separately
        # before any preflight write or reset.
        ignored_hidden = find_ignored_hidden_supported_inputs(corpus_dir)
    if prune_missing and (unscanned_supported or ignored_hidden):
        outside_snapshot = sorted(set(unscanned_supported + ignored_hidden))
        print(
            "--prune-missing refused: CORPUS_DIR contains unscanned hidden or "
            "non-Markdown supported inputs outside this visible Markdown snapshot: "
            + ", ".join(Path(path).name for path in outside_snapshot[:5]),
            file=sys.stderr,
        )
        return 1
    if not sources:
        print("No files matched.", file=sys.stderr)
        return 1

    # The atomic transaction boundary covers standard Markdown.  Refuse broader
    # PDF batches before preflight or a first write instead of committing early
    # sources and failing later ones.
    if pdf_sources and len(sources) > 1:
        if markdown_sources:
            reason = (
                "mixed Markdown/PDF batches are refused before any write; "
                "ingest Markdown and one PDF per transaction"
            )
        else:
            reason = (
                "multi-PDF batches are refused before any write; "
                "ingest exactly one PDF per transaction"
            )
        print(reason, file=sys.stderr)
        return 1

    # Pure input preflight: no store is opened, reset, or deleted until every
    # selected input has been read, parsed and checked for zero chunks/segments.
    preflight_ingestor = StandardCorpusIngestor(
        None,
        corpus_dir=corpus_dir,
        corpus_version=version,
        logger=logger,
    )
    markdown_plan = None
    if markdown_sources:
        collected, preflight_outcomes, preflight_failures = (
            preflight_ingestor.preflight_files(
                markdown_sources,
                tier=args.tier,
                corpus_version=version,
            )
        )
        if preflight_failures or not collected:
            _report_ingest_outcomes(preflight_outcomes, preflight_failures)
            return 1
        markdown_plan = (collected, preflight_outcomes)

    pdf_plan = None
    if pdf_sources:
        pdf_plan = Ingestor(None, logger=logger).prepare_file(pdf_sources[0])
        if not pdf_plan.chunks:
            _report_ingest_outcomes([pdf_plan.outcome], [])
            return 1

    # Preflight is complete: only now may an explicit --reset destructively
    # recreate the store.  A later embedding/write failure is the documented
    # destructive-maintenance window, not a preflight failure.
    store = _build_store(settings, reset=args.reset)
    outcomes = []
    failures = []
    ingestor = StandardCorpusIngestor(
        store,
        corpus_dir=corpus_dir,
        corpus_version=version,
        logger=logger,
    )
    if markdown_plan is not None:
        collected, preflight_outcomes = markdown_plan
        outcomes, failures, _written = ingestor.commit_preflight(
            collected,
            preflight_outcomes,
            corpus_version=version,
            prune_missing=prune_missing,
        )
    elif pdf_plan is not None:
        outcome = Ingestor(store, logger=logger).ingest_prepared(pdf_plan)
        outcomes = [outcome]
        if not outcome.ok:
            failures = [
                {
                    "source_file": pdf_plan.source_name,
                    "page": None,
                    "reason": outcome.error or "not committed",
                }
            ]

    total, all_ok = _report_ingest_outcomes(outcomes, failures)
    # Repository-level report writing is opt-in because only the operator knows
    # whether this CORPUS_DIR is the complete production snapshot. Tests and
    # small local corpora must never overwrite the tracked evaluation report.
    if args.corpus and all_ok and bool(getattr(args, "write_index_report", False)):
        try:
            ingestor.write_index_report(corpus_version=version)
        except (AttributeError, OSError):
            logger.debug("Index report could not be written", exc_info=True)
    print(f"Ingested {total} chunks into '{store.collection_name}' ({store.persist_dir})")
    return 0 if all_ok else 1


def _run_chat(args: argparse.Namespace) -> int:
    """Answer one question through the Route-A retrieval-evaluation graph.

    Args:
        args: Parsed CLI arguments.

    Returns:
        int: Exit code.
    """
    logger = setup_logging(name="rail-crag.chat")
    graph = build_crag_graph()
    result = graph.invoke({"question": args.query})

    if args.json:
        print(
            json.dumps(
                {
                    "question": args.query,
                    "answer": result.get("final_answer", ""),
                    "confidence": result.get("confidence", ""),
                    "confidence_meaning": "retrieval_evaluation_only",
                    "answer_policy": result.get("answer_policy", ""),
                    "citation_check": result.get("citation_check", {}),
                    "retrieval": result.get("retrieval_trace", {}),
                    "sources": official_source_payloads(
                        result.get("answer_evidence", [])
                    ),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    logger.info("confidence=%s", result.get("confidence", "unknown"))
    for doc in result.get("retrieved_documents", []):
        logger.info(
            "  [%.3f] %s (%s)", float(doc.get("score") or 0.0), doc.get("path"), doc.get("source")
        )
    print(result.get("final_answer", ""))
    return 0


def _run_stats(args: argparse.Namespace) -> int:
    """Print index and retrieval configuration.

    Args:
        args: Parsed CLI arguments.

    Returns:
        int: Exit code.
    """
    settings = load_settings(require_keys=False)
    store = get_store(settings)
    retriever = HybridRetriever(
        store,
        rrf_k=settings.rrf_k,
        candidate_pool=settings.candidate_pool,
        default_mode=settings.retrieval_mode,
        default_rerank=settings.rerank,
        reranker=build_reranker(settings),
        query_expansion=settings.query_expansion,
    )
    print(json.dumps(retriever.stats(), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser.

    Returns:
        argparse.ArgumentParser: Parser with ``ingest``, ``chat`` and ``stats``.
    """
    parser = argparse.ArgumentParser(prog="rail-crag", description="Rail-CRAG command line")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    ingest = subparsers.add_parser("ingest", help="parse and index documents")
    source = ingest.add_mutually_exclusive_group(required=True)
    source.add_argument("--file", help="single .md/.markdown/.pdf file")
    source.add_argument("--glob", help="glob pattern, e.g. \"data/**/*.md\"")
    source.add_argument(
        "--corpus",
        action="store_true",
        help=(
            "ingest the default visible Markdown snapshot under CORPUS_DIR "
            "(official A/B/C tiers); hidden files/directories are not included"
        ),
    )
    ingest.add_argument(
        "--tier",
        choices=["A", "B", "C", "D"],
        default=None,
        help="override tier detection for --file/--glob/--corpus",
    )
    ingest.add_argument(
        "--corpus-version",
        default=None,
        help="corpus version stored on chunks (default: CORPUS_VERSION)",
    )
    ingest.add_argument(
        "--reset",
        action="store_true",
        help=(
            "after all inputs pass preflight, drop existing collections before "
            "writing (embedding/write failure after that point can leave them empty)"
        ),
    )
    ingest.add_argument(
        "--prune-missing",
        action="store_true",
        help=(
            "explicit visible full Markdown snapshot: after every selected source "
            "commits, remove active --corpus sources not present in the snapshot; "
            "valid only with --corpus; refuses before writes when hidden or "
            "non-Markdown supported inputs are present"
        ),
    )
    ingest.add_argument(
        "--write-index-report",
        action="store_true",
        help=(
            "after a fully successful --corpus snapshot, rewrite "
            "data/index_report.json from the committed index"
        ),
    )

    chat = subparsers.add_parser("chat", help="run one question through CRAG")
    chat.add_argument("--query", required=True, help="question to answer")
    chat.add_argument("--json", action="store_true", help="print the full result as JSON")

    subparsers.add_parser("stats", help="print index and retrieval configuration")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch the selected subcommand.

    Args:
        argv: Optional argument list (tests).

    Returns:
        int: Process exit code.
    """
    configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.mode == "ingest":
            return _run_ingest(args)
        if args.mode == "chat":
            return _run_chat(args)
        return _run_stats(args)
    except SettingsError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except IndexMismatchError as exc:
        print(f"index mismatch: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
