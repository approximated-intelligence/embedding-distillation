import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import json

import torch
from transformers import AutoTokenizer

from model_definition import ModernBertWithSparseHeadModel


def encode_sparse_dicts(
    model: ModernBertWithSparseHeadModel,
    tokenizer,
    texts: list[str],
    top_k: int | None = None,
    min_weight: float = 0.0,
    max_length: int = 512,
    pad_to: int = 16,
) -> list[dict]:
    device = next(model.parameters()).device
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding="longest",
        pad_to_multiple_of=pad_to,
        truncation=True,
        max_length=max_length,
    ).to(device)

    with torch.no_grad():
        embeddings = model(**inputs)["embeddings"]  # [batch_size, vocab_size]

    results = []
    for row in embeddings:
        nonzero_mask = row > min_weight
        (nonzero_ids_tensor,) = torch.nonzero(nonzero_mask, as_tuple=True)
        nonzero_ids = nonzero_ids_tensor.tolist()
        nonzero_weights = row[nonzero_mask].float().tolist()

        # Sort descending by weight
        pairs = sorted(
            ((w, tid) for tid, w in zip(nonzero_ids, nonzero_weights)),
            reverse=True,
        )
        if top_k is not None:
            pairs = pairs[:top_k]

        id_weights = {int(tok_id): round(float(w), 6) for w, tok_id in pairs}
        token_weights = {
            tokenizer.decode([int(tok_id)]): round(float(w), 6) for w, tok_id in pairs
        }
        token_ids = {
            tokenizer.decode([int(tok_id)]): int(tok_id) for _, tok_id in pairs
        }

        results.append(
            {
                "num_active": len(id_weights),
                "tokens": token_weights,
                "token_ids": token_ids,
                "ids": id_weights,
            }
        )

    return results, embeddings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect readable token and ID sparse weights from a trained checkpoint."
    )
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to saved checkpoint directory (e.g. ./checkpoints-warmup/checkpoint-500)",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="models/ettin-encoder-17m",
        help="Path to tokenizer directory (defaults to models/ettin-encoder-17m)",
    )
    parser.add_argument(
        "--text",
        type=str,
        action="append",
        help="Text to encode (can be passed multiple times)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional cap on top-K highest-weight active tokens",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.0,
        help="Minimum activation weight threshold (default: > 0.0)",
    )
    parser.add_argument(
        "--passage",
        type=str,
        action="append",
        help="Passage to score against queries (can be passed multiple times)",
    )
    args = parser.parse_args()

    texts = args.text or [
        "Was ist die Hauptstadt von Deutschland?",
        "BM25 ist ein lexikalisches Retrieval-Verfahren für Suchmaschinen.",
    ]
    passages = args.passage or [
        "Berlin ist die Hauptstadt und ein Land der Bundesrepublik Deutschland.",
        "Paris ist die Hauptstadt von Frankreich.",
        "BM25 ist eine Ranking-Funktion für Information Retrieval, die Dokumente anhand übereinstimmender Suchbegriffe bewertet.",
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, use_fast=True
    )
    model = ModernBertWithSparseHeadModel.from_pretrained(
        args.checkpoint, local_files_only=True
    ).to(device)
    model.eval()

    query_outputs, q_embs = encode_sparse_dicts(
        model=model,
        tokenizer=tokenizer,
        texts=texts,
        top_k=args.top_k,
        min_weight=args.min_weight,
    )
    passage_outputs, p_embs = encode_sparse_dicts(
        model=model,
        tokenizer=tokenizer,
        texts=passages,
        top_k=args.top_k,
        min_weight=args.min_weight,
    )

    sim_matrix = (q_embs.float() @ p_embs.float().T).cpu()

    def _fmt_sparse(sparse_out: dict) -> str:
        toks = ", ".join(f"{t!r}:{w:.3f}" for t, w in sparse_out["tokens"].items())
        tids = ", ".join(f"{t!r}:{i}" for t, i in sparse_out["token_ids"].items())
        return f"  tokens ({sparse_out['num_active']}): {{{toks}}}\n  token_ids:   {{{tids}}}"

    print("=== Queries ===", flush=True)
    for idx, (text, sparse_out) in enumerate(zip(texts, query_outputs)):
        print(f"[Q{idx}] {text!r}", flush=True)
        print(_fmt_sparse(sparse_out), flush=True)

    print("\n=== Passages ===", flush=True)
    for idx, (p_text, p_out) in enumerate(zip(passages, passage_outputs)):
        print(f"[P{idx}] {p_text!r}", flush=True)
        print(_fmt_sparse(p_out), flush=True)

    print("\n=== Query–Passage Interaction Matrix (PyTorch) ===", flush=True)
    print(sim_matrix, flush=True)

    print("\n=== Breakdown ===", flush=True)
    for qi, q_out in enumerate(query_outputs):
        q_ids = q_out["ids"]
        for pi, p_out in enumerate(passage_outputs):
            p_ids = p_out["ids"]
            shared = sorted(
                (
                    (
                        q_ids[tid] * p_ids[tid],
                        tokenizer.decode([tid]),
                        q_ids[tid],
                        p_ids[tid],
                    )
                    for tid in (q_ids.keys() & p_ids.keys())
                ),
                reverse=True,
            )
            dot_score = float(sim_matrix[qi, pi])
            terms = ", ".join(
                f"{tok!r}:{prod:.3f} ({qw:.2f}*{pw:.2f})"
                for prod, tok, qw, pw in shared
            )
            print(
                f"[Q{qi} x P{pi}] dot={dot_score:.4f} | {terms or 'no overlap'}",
                flush=True,
            )


if __name__ == "__main__":
    main()
