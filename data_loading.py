import csv
import sys
from functools import wraps

from datasets import (
    Dataset,
    DownloadConfig,
    IterableDataset,
    concatenate_datasets,
    interleave_datasets,
    load_dataset,
)
from huggingface_hub import hf_hub_download


def batch_expand_germanquad(batch):
    # Each question-context pair is positive → label = 1
    expanded = [(q, ctx, 1) for q, ctx in zip(batch["question"], batch["context"])]

    queries, passages, labels = zip(*expanded) if expanded else ([], [], [])

    return {"query": list(queries), "passage": list(passages), "label": list(labels)}


def batch_expand_germandpr(batch):
    expanded = [
        (q, text, label)
        for q, pos_ctx, neg_ctx, hard_ctx in zip(
            batch["question"],
            batch["positive_ctxs"],
            batch["negative_ctxs"],
            batch["hard_negative_ctxs"],
        )
        for text, label in (
            [(t, 1) for t in pos_ctx.get("text", [])]
            + [(t, 0) for t in neg_ctx.get("text", [])]
            + [(t, 0) for t in hard_ctx.get("text", [])]
        )
    ]

    queries, passages, labels = zip(*expanded) if expanded else ([], [], [])

    return {"query": list(queries), "passage": list(passages), "label": list(labels)}


def batch_expand_mmarco(batch):
    # Generate all (query, passage, label) tuples in one pass
    expanded = [
        (q, p, label)
        for q, pos, neg in zip(batch["query"], batch["positive"], batch["negative"])
        for p, label in [(pos, 1), (neg, 0)]
    ]

    # Unzip into separate lists; handle empty batch
    queries, passages, labels = zip(*expanded) if expanded else ([], [], [])

    return {"query": list(queries), "passage": list(passages), "label": list(labels)}


def offline_first(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, local_files_only=True, **kwargs)
        except Exception:
            return fn(*args, local_files_only=False, **kwargs)

    return wrapper


@offline_first
def _cached_load_dataset(path: str, local_files_only: bool = True, **kwargs):
    return load_dataset(
        path,
        download_config=DownloadConfig(local_files_only=local_files_only),
        **kwargs,
    )


def load_germanquad(split="train"):
    """
    Load GermanQuAD dataset and expand into query-passage-label format.
    """
    ds = _cached_load_dataset(
        "deepset/germanquad", split=split, revision="refs/convert/parquet"
    )
    return ds.map(batch_expand_germanquad, batched=True, remove_columns=ds.column_names)


def load_germandpr(split="train"):
    """
    Load German DPR dataset and expand into query-passage-label format.
    """
    ds = _cached_load_dataset(
        "deepset/germandpr", split=split, revision="refs/convert/parquet"
    )
    return ds.map(batch_expand_germandpr, batched=True, remove_columns=ds.column_names)


csv.field_size_limit(sys.maxsize)


@offline_first
def _cached_hub_download(filename: str, local_files_only: bool = True) -> str:
    return hf_hub_download(
        repo_id="unicamp-dl/mmarco",
        filename=filename,
        repo_type="dataset",
        local_files_only=local_files_only,
    )


def _load_tsv_map(repo_path):
    local_path = _cached_hub_download(repo_path)
    mapping = {}
    with open(local_path, "r", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) >= 2:
                doc_id, text = row[:2]
                mapping[doc_id] = text
    return mapping


def load_mmarco(split="train", lang="german", max_samples=None):
    """
    Load mMARCO dataset directly from unicamp-dl/mmarco TSV files
    and expand into query-passage-label format.
    """
    collection = _load_tsv_map(f"data/google/collections/{lang}_collection.tsv")
    queries = _load_tsv_map(f"data/google/queries/train/{lang}_queries.train.tsv")
    triples_path = _cached_hub_download("data/triples.train.ids.small.tsv")

    def gen():
        count = 0
        with open(triples_path, "r", encoding="utf-8") as f:
            for qid, pos_id, neg_id in csv.reader(
                f, delimiter="\t", quoting=csv.QUOTE_NONE
            ):
                if qid in queries and pos_id in collection and neg_id in collection:
                    yield {
                        "query": queries[qid],
                        "passage": collection[pos_id],
                        "label": 1,
                    }
                    yield {
                        "query": queries[qid],
                        "passage": collection[neg_id],
                        "label": 0,
                    }
                    count += 1
                    if max_samples is not None and count >= max_samples:
                        break

    if max_samples is not None:
        return Dataset.from_generator(gen)

    return IterableDataset.from_generator(gen)


mmarco_languages = ["english", "german", "french"]


def load_mmarco_multilang(languages=mmarco_languages, split="train", max_samples=None):
    datasets_per_lang = [
        load_mmarco(split=split, lang=lang, max_samples=max_samples)
        for lang in languages
    ]
    if max_samples is not None:
        return concatenate_datasets(datasets_per_lang)

    n = len(datasets_per_lang)
    return interleave_datasets(
        datasets_per_lang,
        probabilities=[1 / n] * n,
        seed=42,
        stopping_strategy="all_exhausted",
    ).shuffle(seed=42, buffer_size=50_000)


def make_cross_product_dataset(queries, passages):
    data = [
        {"query": q, "passage": p, "label": 1 if i == j else 0}
        for i, q in enumerate(queries)
        for j, p in enumerate(passages)
    ]
    return Dataset.from_list(data)


def passthrough_collator(features):
    batch = {}
    for k in features[0].keys():
        batch[k] = [f[k] for f in features]
    return batch
