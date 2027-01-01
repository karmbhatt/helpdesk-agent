"""Measure retrieval quality. Needs no LLM or API key:  python -m evals.retrieval_eval"""

import argparse
import json
from pathlib import Path

from app.config import settings
from app.retrieval import Retriever, load_chunks


def evaluate(retriever: Retriever, cases: list[dict], mode: str) -> dict[str, float]:
    ranks = []
    for case in cases:
        ids = [c["id"] for c in retriever.search(case["q"], k=10, mode=mode)]
        ranks.append(ids.index(case["expect"]) + 1 if case["expect"] in ids else None)
    n = len(cases)
    return {
        "hit@1": sum(r == 1 for r in ranks) / n,
        "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-hit3", type=float, default=0.0, help="fail below this (for CI)")
    args = parser.parse_args()

    cases = json.loads(Path(__file__).with_name("questions.json").read_text())
    chunks = load_chunks(settings.kb_dir)
    unknown = {c["expect"] for c in cases} - {c["id"] for c in chunks}
    if unknown:
        raise SystemExit(f"Questions expect chunks that do not exist: {unknown}")

    retriever = Retriever(chunks)
    print(f"{len(cases)} questions, {len(chunks)} chunks\n")
    print(f"{'mode':<10}{'hit@1':>8}{'hit@3':>8}{'mrr':>8}")
    results = {}
    for mode in ("keyword", "vector", "hybrid"):
        m = results[mode] = evaluate(retriever, cases, mode)
        print(f"{mode:<10}{m['hit@1']:>8.2f}{m['hit@3']:>8.2f}{m['mrr']:>8.2f}")
    active = results[settings.retrieval_mode]["hit@3"]
    if active < args.min_hit3:
        raise SystemExit(f"{settings.retrieval_mode} hit@3 {active:.2f} is below {args.min_hit3}")


if __name__ == "__main__":
    main()
