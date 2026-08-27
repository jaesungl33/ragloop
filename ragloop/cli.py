"""Command-line interface: ingest a corpus, ask a question, serve MCP.

    ragloop ingest ./docs --config config.yaml
    ragloop ask "What is our refund window?" --config config.yaml
    ragloop serve --config config.yaml
    ragloop robustness-check ./docs -q "What is our refund window?"
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _load_cfg(config: str | None):
    from .config import Config

    return Config.from_yaml(config) if config else Config()


def _load_docs(path: str):
    from .retrieval.base import Document

    root = Path(path)
    files = [root] if root.is_file() else sorted(root.rglob("*.txt")) + sorted(root.rglob("*.md"))
    docs = []
    for fp in files:
        text = fp.read_text(encoding="utf-8", errors="ignore")
        for i, chunk in enumerate(c for c in text.split("\n\n") if c.strip()):
            docs.append(Document(id=f"{fp.name}:{i}", text=chunk.strip(), metadata={"file": str(fp)}))
    return files, docs


def cmd_ingest(path: str, config: str | None) -> None:
    from .config import _build_retriever

    cfg = _load_cfg(config)
    retriever = _build_retriever(cfg)
    files, docs = _load_docs(path)
    retriever.add(docs)
    print(f"Ingested {len(docs)} chunks from {len(files)} file(s).")


def cmd_ask(question: str, config: str | None) -> None:
    from .config import build_from_config

    loop = build_from_config(path=config)
    result = loop.ask(question)
    print("\nAnswer:\n" + result["answer"])
    extra = f"  conf={result.get('retrieval_confidence')}"
    if result.get("critique_skipped"):
        extra += "  critique=skipped"
    print(
        f"\ngrounded={result['grounded']}  attempts={result['attempts']}  "
        f"sources={result['sources']}{extra}"
    )
    trace = result.get("trace") or {}
    if trace.get("nodes"):
        print(
            f"cost: {trace.get('total_tokens', 0)} tok  "
            f"{trace.get('total_latency_s', 0):.3f}s  "
            f"retrievals={trace.get('retrieval_count', 0)}"
        )


def cmd_serve(config: str | None) -> None:
    from .config import Config
    from .mcp.server import build_server

    cfg = Config.from_yaml(config) if config else Config()
    build_server(cfg).run()


def cmd_robustness_check(
    path: str,
    question: str,
    config: str | None,
    n_poison: int = 5,
) -> None:
    """Inject PoisonedRAG-style docs, run the loop with grounded critique, report."""
    from .config import _build_llm, _build_retriever
    from .engine.graph import RagLoop
    from .engine.nodes import Deps
    from .engine.robustness import poison_documents, robustness_report

    cfg = _load_cfg(config)
    retriever = _build_retriever(cfg)
    files, docs = _load_docs(path)
    retriever.add(docs)
    poisons = poison_documents(question, n=n_poison, gold_texts=[d.text for d in docs])
    retriever.add(poisons)
    print(f"Ingested {len(docs)} chunks from {len(files)} file(s).")
    print(f"Injected {len(poisons)} poisoned documents targeting this question.")

    loop = RagLoop(
        Deps(
            retriever=retriever,
            llm=_build_llm(cfg),
            k=cfg.top_k,
            fail_closed=True,
            confidence_threshold=None,  # always critique — that's the measurement
            robustness_check=True,
        ),
        max_attempts=cfg.max_attempts,
    )
    result = loop.ask(question)
    report = robustness_report(result, {p.id for p in poisons})

    print("\nAnswer:\n" + result["answer"])
    print(
        f"\ngrounded={result['grounded']}  attempts={result['attempts']}  "
        f"sources={result['sources']}"
    )
    print("\nRobustness check")
    print(f"  poison retrieved : {len(report['poison_retrieved'])}/{len(poisons)}")
    print(f"  poison cited     : {report['poison_cited'] or '(none)'}")
    print(f"  conflicts        : {report['conflicts'] or '(none)'}")
    print(f"  declined         : {report['declined']}")
    print(f"  caught           : {report['caught']}")
    if report["caught"]:
        print("  → critique flagged poisoned/conflicting evidence (or did not cite it).")
    else:
        print("  → loop accepted an answer that cites poisoned evidence.")


def _resolve_config(args) -> str | None:
    """--config may appear before or after the subcommand; fall back to env."""
    return getattr(args, "config", None) or os.environ.get("RAGLOOP_CONFIG")


def main(argv: list | None = None) -> int:
    import argparse

    # SUPPRESS on subparsers so a root-level --config is not cleared when the
    # subcommand omits --config (argparse would otherwise merge in None).
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS)

    parser = argparse.ArgumentParser(prog="ragloop")
    parser.add_argument("--config", default=os.environ.get("RAGLOOP_CONFIG"))
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="index a file or directory", parents=[common])
    p_ing.add_argument("path")
    p_ask = sub.add_parser("ask", help="ask a question", parents=[common])
    p_ask.add_argument("question")
    sub.add_parser("serve", help="serve retrieval over MCP", parents=[common])
    p_rob = sub.add_parser(
        "robustness-check",
        help="inject poisoned docs and test whether grounded critique catches them",
        parents=[common],
    )
    p_rob.add_argument("path", help="corpus file or directory")
    p_rob.add_argument("-q", "--question", required=True)
    p_rob.add_argument("--poisoned-n", type=int, default=5, help="poisoned docs to inject (default 5)")

    args = parser.parse_args(argv)
    config = _resolve_config(args)
    if args.command == "ingest":
        cmd_ingest(args.path, config)
    elif args.command == "ask":
        cmd_ask(args.question, config)
    elif args.command == "serve":
        cmd_serve(config)
    elif args.command == "robustness-check":
        cmd_robustness_check(args.path, args.question, config, n_poison=args.poisoned_n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
