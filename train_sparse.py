import argparse
import os

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from FlagEmbedding import BGEM3FlagModel
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

from data_loading import (
    load_germandpr,
    load_germanquad,
    load_mmarco_multilang,
    passthrough_collator,
)
from datasets import concatenate_datasets
from metrics_support import (
    benchmark_model,
    prepare_germanquad_for_benchmark,
    sglang_reranker_fn,
)
from model_definition import (
    ModernBertWithActivationHeadModel,
    ModernBertWithSparseHeadModel,
)
from model_support import (
    batch_encode_attached,
    batch_encode_bge_m3,
    batch_encode_detached,
)


class DetachedPooledEmbedderTrainer(Trainer):
    def __init__(
        self,
        model=None,
        model_tokenizer=None,
        activation_head=None,
        bge_m3_model=None,
        bge_m3_tokenizer=None,
        query_max_length=None,
        query_pad_to=None,
        passage_max_length=None,
        passage_pad_to=None,
        batch_size=None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, model=model, **kwargs)
        self.model_tokenizer = model_tokenizer
        self.activation_head = activation_head
        self.bge_m3_model = bge_m3_model
        self.bge_m3_tokenizer = bge_m3_tokenizer
        self.query_max_length = query_max_length
        self.query_pad_to = query_pad_to
        self.passage_max_length = passage_max_length
        self.passage_pad_to = passage_pad_to
        self.batch_size = batch_size

        # Freeze parent model
        for param in self.model.parameters():
            param.requires_grad = False

        # Ensure activation_head is trainable
        for param in self.activation_head.parameters():
            param.requires_grad = True

        # Make the HF Trainer aware of the activation_head
        self.model.activation_head = self.activation_head

    def create_optimizer(self):
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(
                self.activation_head.parameters(),
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
            )
        return self.optimizer

    def save_model(self, output_dir=None, _internal_call=False):
        super().save_model(output_dir, _internal_call=_internal_call)
        torch.save(
            self.activation_head.state_dict(),
            os.path.join(output_dir, "activation_head.pt"),
        )

    def compute_loss(
        self, model, inputs, num_items_in_batch=None, return_outputs=False
    ):
        # inputs contains raw 'query', 'passage', 'label'
        # print(inputs)
        # exit(1)
        queries = inputs["query"]
        passages = inputs["passage"]
        # labels = inputs["label"].float()

        with torch.no_grad():
            # Teacher embeddings
            query_teacher_emb = batch_encode_bge_m3(
                self.bge_m3_model,
                self.bge_m3_tokenizer,
                queries,
                batch_size=self.batch_size,
                padding="longest",
                truncation=True,
                max_length=self.query_max_length,
                pad_to=self.query_pad_to,
            ).float()
            passage_teacher_emb = batch_encode_bge_m3(
                self.bge_m3_model,
                self.bge_m3_tokenizer,
                passages,
                batch_size=self.batch_size,
                padding="longest",
                truncation=True,
                max_length=self.passage_max_length,
                pad_to=self.passage_pad_to,
            ).float()

            # Similarity matrix
            sim_teacher = query_teacher_emb @ passage_teacher_emb.transpose(-2, -1)

            # Z-score normalization
            sim_teacher = (sim_teacher - sim_teacher.mean()) / sim_teacher.std().clamp(
                min=1e-6
            )

        # Student embeddings
        query_student_emb = batch_encode_detached(
            model,
            self.model_tokenizer,
            self.activation_head,
            queries,
            batch_size=self.batch_size,
            padding="longest",
            truncation=True,
            max_length=self.query_max_length,
            pad_to=self.query_pad_to,
        )
        passage_student_emb = batch_encode_detached(
            model,
            self.model_tokenizer,
            self.activation_head,
            passages,
            batch_size=self.batch_size,
            padding="longest",
            truncation=True,
            max_length=self.passage_max_length,
            pad_to=self.passage_pad_to,
        )

        # Similarity matrix
        sim_student = query_student_emb @ passage_student_emb.transpose(-2, -1)

        # Z-score normalization
        sim_student = (sim_student - sim_student.mean()) / sim_student.std().clamp(
            min=1e-6
        )

        # MSE loss
        loss = torch.nn.functional.mse_loss(sim_student, sim_teacher)

        return (loss, sim_student) if return_outputs else loss


class AttachedPooledEmbedderTrainer(Trainer):
    def __init__(
        self,
        model=None,
        model_tokenizer=None,
        bge_m3_model=None,
        bge_m3_tokenizer=None,
        query_max_length=None,
        query_pad_to=None,
        passage_max_length=None,
        passage_pad_to=None,
        batch_size=None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, model=model, **kwargs)
        self.model_tokenizer = model_tokenizer
        self.bge_m3_model = bge_m3_model
        self.bge_m3_tokenizer = bge_m3_tokenizer
        self.query_max_length = query_max_length
        self.query_pad_to = query_pad_to
        self.passage_max_length = passage_max_length
        self.passage_pad_to = passage_pad_to
        self.batch_size = batch_size

    def compute_loss(
        self, model, inputs, num_items_in_batch=None, return_outputs=False
    ):
        # inputs contains raw 'query', 'passage', 'label'
        # print(inputs)
        # exit(1)
        queries = inputs["query"]
        passages = inputs["passage"]
        # labels = inputs["label"].float()

        with torch.no_grad():
            # Teacher embeddings
            query_teacher_emb = batch_encode_bge_m3(
                self.bge_m3_model,
                self.bge_m3_tokenizer,
                queries,
                batch_size=self.batch_size,
                padding="longest",
                truncation=True,
                max_length=self.query_max_length,
                pad_to=self.query_pad_to,
            ).float()
            passage_teacher_emb = batch_encode_bge_m3(
                self.bge_m3_model,
                self.bge_m3_tokenizer,
                passages,
                batch_size=self.batch_size,
                padding="longest",
                truncation=True,
                max_length=self.passage_max_length,
                pad_to=self.passage_pad_to,
            ).float()

            # Similarity matrix
            sim_teacher = query_teacher_emb @ passage_teacher_emb.transpose(-2, -1)

            # Z-score normalization
            sim_teacher = (sim_teacher - sim_teacher.mean()) / sim_teacher.std().clamp(
                min=1e-6
            )

        # Student embeddings
        query_student_emb = batch_encode_attached(
            model,
            self.model_tokenizer,
            queries,
            batch_size=self.batch_size,
            padding="longest",
            truncation=True,
            max_length=self.query_max_length,
            pad_to=self.query_pad_to,
        )
        passage_student_emb = batch_encode_attached(
            model,
            self.model_tokenizer,
            passages,
            batch_size=self.batch_size,
            padding="longest",
            truncation=True,
            max_length=self.passage_max_length,
            pad_to=self.passage_pad_to,
        )

        # Similarity matrix
        sim_student = query_student_emb @ passage_student_emb.transpose(-2, -1)

        # Z-score normalization
        sim_student = (sim_student - sim_student.mean()) / sim_student.std().clamp(
            min=1e-6
        )

        # MSE loss
        loss = torch.nn.functional.mse_loss(sim_student, sim_teacher)

        return (loss, sim_student) if return_outputs else loss


class RecallEvaluationCallback(TrainerCallback):
    def __init__(
        self,
        model_tokenizer=None,
        eval_queries=None,
        eval_passages=None,
        labels_per_query=None,
        k_values=None,
        batch_size=32,
        rerank_fn=None,
        rerank_k=None,
    ):
        """
        Args:
            eval_queries: list of unique query strings
            eval_passages: list of unique passage strings
            labels_per_query: dict mapping query -> full-length binary label array for all passages
            k_values: list like [1, 5, 10, 20, 50, 100]
            model_tokenizer: tokenizer for the student model
            batch_size: batch size for encoding
            rerank_fn: optional reranker function(queries, top_k_passages) -> reranked_indices
            rerank_k: rerank top-k (must be >= max(k_values))
        """
        self.eval_queries = eval_queries
        self.eval_passages = eval_passages
        self.labels_per_query = labels_per_query
        self.k_values = k_values
        self.model_tokenizer = model_tokenizer
        self.batch_size = batch_size
        self.rerank_fn = rerank_fn
        self.rerank_k = rerank_k

    def on_save(self, args, state, control, model, **kwargs):
        """Compute recall@k evaluation when model is saved."""
        if not state.is_world_process_zero:
            return
        print("Computing recall@k evaluation... ", end="", flush=True)

        # Validate rerank_k
        if self.rerank_fn is not None:
            if self.rerank_k is None:
                raise ValueError(
                    "rerank_k must be specified when rerank_fn is provided"
                )
            if self.rerank_k < max(self.k_values):
                raise ValueError(
                    f"rerank_k ({self.rerank_k}) must be >= max(k_values) ({max(self.k_values)})"
                )

        # Benchmark with proper full-length inputs
        was_training = model.training
        model.eval()
        recalls = benchmark_model(
            model=model,
            tokenizer=self.model_tokenizer,
            eval_queries=self.eval_queries,
            eval_passages=self.eval_passages,
            labels_per_query=self.labels_per_query,
            k_values=self.k_values,
            batch_size=self.batch_size,
            rerank_fn=self.rerank_fn,
            rerank_k=self.rerank_k,
        )
        if was_training:
            model.train()

        print("Recall:", end="", flush=True)
        # Log results safely
        for k, recall_val in recalls.items():
            state.log_history.append(
                {"eval_recall@{}".format(k): recall_val, "step": state.global_step}
            )
            print(f" @{k}:{recall_val:.2f}", end="", flush=True)
        print("", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description="Distill sparse/pooled embeddings from BGE-M3."
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Per-device batch size"
    )
    parser.add_argument(
        "--grad-accum", type=int, default=1, help="Gradient accumulation steps"
    )
    cli_args = parser.parse_args()
    assert cli_args.batch_size >= 1, "--batch-size must be >= 1"
    assert cli_args.grad_accum >= 1, "--grad-accum must be >= 1"
    query_max_length = 512
    query_pad_to = 16
    passage_max_length = 2048
    passage_pad_to = 64
    batch_size = cli_args.batch_size
    dropout = 0.1
    learning_rate = 2e-4
    evaluate_at_k = [1, 5, 10, 20, 50]

    base_url = os.environ.get("RERANKER_BASE_URL", "http://localhost:30000/v1")

    # set default device
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if torch.cuda.is_available():
        if local_rank >= 0:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    # use fast float32 computations
    torch.set_float32_matmul_precision("high")

    # Load datasets
    eval_dataset = load_germanquad(split="test")
    warmup_dataset = concatenate_datasets(
        [load_germandpr(split="train"), load_germanquad(split="train")]
    ).shuffle(seed=42)

    # model_class = BGEM3FlagModel("models/bge-m3", use_fp16=True)
    model_class = BGEM3FlagModel(
        "models/bge-m3",
        pooling_method="mean",
        use_fp16=True,
        devices=[str(device)],
    )

    bge_m3_tokenizer = model_class.tokenizer
    assert bge_m3_tokenizer.is_fast, "Expected fast tokenizer for bge-m3"
    bge_m3_model = model_class.model
    bge_m3_model.to(device)

    student_tokenizer = AutoTokenizer.from_pretrained(
        "models/ettin-encoder-17m", local_files_only=True, use_fast=True
    )
    student_model = ModernBertWithSparseHeadModel.from_pretrained(
        "models/ettin-encoder-17m", local_files_only=True
    )

    student_model.setup_for_training()
    student_model.to(device)

    # Convert to unique queries/passages + labels_per_query
    unique_queries, unique_passages, labels_per_query = (
        prepare_germanquad_for_benchmark(eval_dataset)
    )

    # Benchmark with proper full-length inputs
    recalls = benchmark_model(
        model=student_model,
        tokenizer=student_tokenizer,
        eval_queries=unique_queries,
        eval_passages=unique_passages,
        labels_per_query=labels_per_query,
        k_values=evaluate_at_k,
        batch_size=batch_size,
        # rerank_fn=lambda q, p: sglang_reranker_fn(q, p, base_url=base_url),
        # rerank_k=50
    )

    print("Initial Recall:", end="", flush=True)
    # Log results safely
    for k, recall_val in recalls.items():
        print(f" @{k}:{recall_val:.2f}", end="", flush=True)
    print(".", flush=True)

    # Instantiate callback
    recall_callback = RecallEvaluationCallback(
        model_tokenizer=student_tokenizer,
        eval_queries=unique_queries,
        eval_passages=unique_passages,
        labels_per_query=labels_per_query,
        k_values=evaluate_at_k,
        batch_size=batch_size,
        # rerank_fn=lambda q, p: sglang_reranker_fn(q, p, base_url=base_url),
        # rerank_k=50
    )

    common_trainer_kwargs = dict(
        model=student_model,
        data_collator=passthrough_collator,
        model_tokenizer=student_tokenizer,
        bge_m3_model=bge_m3_model,
        bge_m3_tokenizer=bge_m3_tokenizer,
        query_max_length=query_max_length,
        query_pad_to=query_pad_to,
        passage_max_length=passage_max_length,
        passage_pad_to=passage_pad_to,
        batch_size=batch_size,
        callbacks=[recall_callback],
    )

    warmup_args = TrainingArguments(
        output_dir="./checkpoints-warmup",
        num_train_epochs=1,
        per_device_train_batch_size=batch_size,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        warmup_steps=150,
        logging_steps=50,
        save_strategy="steps",
        save_steps=100,
        bf16=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
        gradient_accumulation_steps=cli_args.grad_accum,
    )

    warmup_trainer = AttachedPooledEmbedderTrainer(
        args=warmup_args, train_dataset=warmup_dataset, **common_trainer_kwargs
    )
    warmup_trainer.train()

    mmarco_dataset = load_mmarco_multilang(split="train")

    mmarco_args = TrainingArguments(
        output_dir="./checkpoints-mmarco",
        max_steps=100_000,
        per_device_train_batch_size=batch_size,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        logging_steps=100,
        save_strategy="steps",
        save_steps=5_000,
        bf16=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to="none",
        gradient_accumulation_steps=cli_args.grad_accum,
    )

    mmarco_trainer = AttachedPooledEmbedderTrainer(
        args=mmarco_args, train_dataset=mmarco_dataset, **common_trainer_kwargs
    )
    mmarco_trainer.train()


if __name__ == "__main__":
    main()
