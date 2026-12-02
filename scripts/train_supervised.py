"""Train Supervised SimCSE with Vietnamese hard negatives on local GPU or Kaggle."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
from datetime import timedelta
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from scripts.validate_supervised_data import validate_file


def supervised_contrastive_loss(
    anchors: torch.Tensor,
    positives: torch.Tensor,
    hard_negatives: torch.Tensor,
    temperature: float = 0.05,
    hard_negative_weight: float = 1.0,
    rel_margin: float | None = None,
    margin_weight: float = 0.0,
    symmetric: bool = False,
) -> torch.Tensor:
    """InfoNCE with in-batch negatives plus row-wise hard negative logit bias and relative margin."""
    anchors = F.normalize(anchors.float(), dim=-1)
    positives = F.normalize(positives.float(), dim=-1)
    hard_negatives = F.normalize(hard_negatives.float(), dim=-1)

    batch_size = anchors.size(0)
    labels = torch.arange(batch_size, device=anchors.device)
    diagonal = torch.arange(batch_size, device=anchors.device)

    def _info_nce(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        logits = torch.cat(
            ((query @ key.T) / temperature, (query @ hard_negatives.T) / temperature),
            dim=1,
        )
        if hard_negative_weight:
            weights = torch.zeros_like(logits)
            weights[diagonal, batch_size + diagonal] = hard_negative_weight
            logits = logits + weights
        return F.cross_entropy(logits, labels)

    loss = _info_nce(anchors, positives)
    if symmetric:
        loss = 0.5 * (loss + _info_nce(positives, anchors))

    if margin_weight > 0.0 and rel_margin is not None:
        pair_pos = (anchors * positives).sum(dim=-1)
        pair_neg = (anchors * hard_negatives).sum(dim=-1)
        loss = loss + margin_weight * F.relu(pair_neg - pair_pos + rel_margin).pow(2).mean()

    return loss


def _identity(text: str) -> str:
    return text


def _resolve_segmenter(mode: str, model_name_or_path: str, tokenizer):
    """Return a sentence segmentation callable when PhoBERT tokenization requires PyVi."""
    if mode == "none":
        return _identity
    use_pyvi = mode == "pyvi"
    if mode == "auto":
        name_hint = f"{model_name_or_path} {tokenizer.__class__.__name__}".lower()
        use_pyvi = "phobert" in name_hint
    if not use_pyvi:
        return _identity
    from pyvi.ViTokenizer import tokenize

    return tokenize


class PairDataset(Dataset):
    def __init__(self, path: str | Path, segment_fn=None):
        self.rows: list[tuple[str, str, str]] = []
        seg = segment_fn or _identity
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                self.rows.append((
                    seg(row["sent0"].strip()),
                    seg(row["sent1"].strip()),
                    seg(row["sent2"].strip()),
                ))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, str, str]:
        return self.rows[index]


def make_collator(tokenizer, max_length: int):
    def collate(rows):
        columns = list(zip(*rows))
        encoded = [
            tokenizer(
                list(column),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            for column in columns
        ]
        return [{key: value for key, value in item.items()} for item in encoded]

    return collate


def _load_optional_checkpoint_state(model_name_or_path: str) -> dict[str, torch.Tensor] | None:
    path = Path(model_name_or_path)
    if path.is_dir():
        for candidate in (path / "2_Dense" / "model.safetensors", path / "model.safetensors"):
            if candidate.exists():
                return load_file(str(candidate))
        return None
    try:
        from huggingface_hub import hf_hub_download

        st_path = hf_hub_download(model_name_or_path, "model.safetensors")
        return load_file(st_path)
    except Exception:
        return None


class SimCSESupervisedModel(nn.Module):
    """Backbone encoder paired with SimCSE's pooling and optional MLP projection."""

    def __init__(self, model_name_or_path: str, pooler_type: str = "cls"):
        super().__init__()
        # Disable RobertaPooler so DDP never sees an unused pooler parameter.
        self.encoder = AutoModel.from_pretrained(model_name_or_path, add_pooling_layer=False)
        self.pooler_type = pooler_type
        hidden_size = int(self.encoder.config.hidden_size)
        self.mlp = nn.Linear(hidden_size, hidden_size) if pooler_type == "cls" else None
        if self.mlp is not None:
            self._init_mlp_from_checkpoint(model_name_or_path)

    def _init_mlp_from_checkpoint(self, model_name_or_path: str) -> None:
        state = _load_optional_checkpoint_state(model_name_or_path)
        if not state:
            return
        for weight_key, bias_key in (
            ("mlp.dense.weight", "mlp.dense.bias"),
            ("linear.weight", "linear.bias"),
            ("roberta.pooler.dense.weight", "roberta.pooler.dense.bias"),
        ):
            if weight_key in state and bias_key in state:
                with torch.no_grad():
                    self.mlp.weight.copy_(state[weight_key])
                    self.mlp.bias.copy_(state[bias_key])
                return

    def forward(self, **encoded) -> torch.Tensor:
        outputs = self.encoder(**encoded, return_dict=True)
        if self.pooler_type == "mean":
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            return (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        cls_vec = outputs.last_hidden_state[:, 0]
        if self.pooler_type == "cls":
            return torch.tanh(self.mlp(cls_vec))
        return cls_vec


def save_sentence_transformer_checkpoint(
    output_dir: Path,
    model: SimCSESupervisedModel,
    tokenizer,
    max_length: int,
) -> None:
    """Save encoder, tokenizer, Pooling, and Dense MLP in SentenceTransformer format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    hidden_size = int(model.encoder.config.hidden_size)
    (output_dir / "sentence_bert_config.json").write_text(
        json.dumps({"max_seq_length": max_length, "do_lower_case": False}, indent=2),
        encoding="utf-8",
    )

    pooling_dir = output_dir / "1_Pooling"
    pooling_dir.mkdir(parents=True, exist_ok=True)
    is_mean = model.pooler_type == "mean"
    pooling_cfg = {
        "embedding_dimension": hidden_size,
        "pooling_mode_cls_token": not is_mean,
        "pooling_mode_mean_tokens": is_mean,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
        "pooling_mode_weightedmean_tokens": False,
        "pooling_mode_lasttoken": False,
        "pooling_mode": "mean" if is_mean else "cls",
        "include_prompt": True,
    }
    (pooling_dir / "config.json").write_text(json.dumps(pooling_cfg, indent=2), encoding="utf-8")

    modules = [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    ]
    if model.mlp is not None:
        dense_dir = output_dir / "2_Dense"
        dense_dir.mkdir(parents=True, exist_ok=True)
        dense_cfg = {
            "in_features": hidden_size,
            "out_features": hidden_size,
            "bias": True,
            "activation_function": "torch.nn.modules.activation.Tanh",
            "module_input_name": "sentence_embedding",
            "module_output_name": "sentence_embedding",
        }
        (dense_dir / "config.json").write_text(json.dumps(dense_cfg, indent=2), encoding="utf-8")
        save_file(
            {
                "linear.weight": model.mlp.weight.detach().cpu().contiguous(),
                "linear.bias": model.mlp.bias.detach().cpu().contiguous(),
            },
            str(dense_dir / "model.safetensors"),
        )
        modules.append({"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"})

    (output_dir / "modules.json").write_text(json.dumps(modules, indent=2), encoding="utf-8")


def _gather_embeddings(tensor: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return tensor
    gathered = [torch.zeros_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor.contiguous())
    gathered[dist.get_rank()] = tensor
    return torch.cat(gathered, dim=0)


def _is_main_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _split_train_holdout(
    rows: list[tuple[str, str, str]],
    holdout_ratio: float,
    seed: int,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    if holdout_ratio <= 0:
        return rows, []
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    holdout_size = max(1, int(len(shuffled) * holdout_ratio))
    return shuffled[holdout_size:], shuffled[:holdout_size]


@torch.no_grad()
def evaluate_rows(
    model: SimCSESupervisedModel,
    tokenizer,
    texts: list[str],
    max_length: int,
    device: torch.device,
) -> dict[str, float]:
    """Pairwise accuracy and margin on an (anchor, positive, hard_negative) holdout split."""
    was_training = model.training
    model.eval()
    vecs = []
    for start in range(0, len(texts), 64):
        enc = tokenizer(
            texts[start : start + 64],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {key: value.to(device) for key, value in enc.items()}
        vecs.append(F.normalize(model(**enc).float(), dim=-1).cpu())
    if was_training:
        model.train()

    all_vecs = torch.cat(vecs, dim=0)
    pos_scores = (all_vecs[0::3] * all_vecs[1::3]).sum(dim=-1)
    neg_scores = (all_vecs[0::3] * all_vecs[2::3]).sum(dim=-1)
    return {
        "pos_mean": float(pos_scores.mean()),
        "neg_mean": float(neg_scores.mean()),
        "margin": float((pos_scores - neg_scores).mean()),
        "pair_acc": float((pos_scores > neg_scores).float().mean()),
    }


def train(args):
    row_count = validate_file(args.train_file)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        if not dist.is_available():
            raise RuntimeError("torch.distributed is unavailable; cannot run multi-GPU training")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        backend = "nccl" if (torch.cuda.is_available() and dist.is_nccl_available()) else "gloo"
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=60))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if _is_main_process():
        print(f"Training rows: {row_count}; device: {device}; world_size: {world_size}; model: {args.model_name_or_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    segment_fn = _resolve_segmenter(args.segmenter, args.model_name_or_path, tokenizer)
    model = SimCSESupervisedModel(args.model_name_or_path, pooler_type=args.pooler_type).to(device)
    model.train()
    if distributed:
        model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )

    all_rows = PairDataset(args.train_file, segment_fn=segment_fn).rows
    train_rows, holdout_rows = _split_train_holdout(all_rows, args.holdout_ratio, args.seed)
    if _is_main_process():
        print(f"train triplets: {len(train_rows)}; holdout triplets: {len(holdout_rows)}")

    class _Rows(Dataset):
        def __len__(self) -> int:
            return len(train_rows)

        def __getitem__(self, index: int):
            return train_rows[index]

    dataset = _Rows()
    sampler = (
        torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=dist.get_rank(), shuffle=True, seed=args.seed
        )
        if distributed
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=len(dataset) >= args.batch_size,
        collate_fn=make_collator(tokenizer, args.max_length),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(loader) / args.gradient_accumulation_steps))
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    use_amp = args.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    optimizer.zero_grad(set_to_none=True)

    holdout_texts = [text for row in holdout_rows for text in row]
    best_score = -1e9
    output_root = Path(args.output_dir)

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        running_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            vectors = []
            for encoded in batch:
                encoded = {key: value.to(device, non_blocking=True) for key, value in encoded.items()}
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    vectors.append(model(**encoded))
            with torch.autocast(device_type=device.type, enabled=False):
                loss = supervised_contrastive_loss(
                    _gather_embeddings(vectors[0]),
                    _gather_embeddings(vectors[1]),
                    _gather_embeddings(vectors[2]),
                    temperature=args.temperature,
                    hard_negative_weight=args.hard_negative_weight,
                    rel_margin=args.rel_margin,
                    margin_weight=args.margin_weight,
                    symmetric=args.symmetric,
                )
                scaled_loss = loss / args.gradient_accumulation_steps
            scaler.scale(scaled_loss).backward()
            if step % args.gradient_accumulation_steps == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            running_loss += float(loss.item())

        avg_loss = running_loss / max(1, len(loader))
        log_msg = f"Epoch {epoch + 1}/{args.epochs} - loss: {avg_loss:.4f} - lr: {scheduler.get_last_lr()[0]:.2e}"
        if holdout_texts:
            core = model.module if distributed else model
            metrics = evaluate_rows(core, tokenizer, holdout_texts, args.max_length, device)
            log_msg += (
                f" | holdout pair_acc={metrics['pair_acc']:.2%}, "
                f"pos={metrics['pos_mean']:.4f}, neg={metrics['neg_mean']:.4f}, margin={metrics['margin']:+.4f}"
            )
            score = metrics["pair_acc"] + 0.5 * metrics["margin"]
            if _is_main_process() and score >= best_score:
                best_score = score
                save_sentence_transformer_checkpoint(output_root / "best", core, tokenizer, args.max_length)
                log_msg += " [saved best]"
            if distributed:
                dist.barrier()
        if _is_main_process():
            print(log_msg)

        if args.save_epoch_checkpoints and _is_main_process():
            ckpt_dir = output_root / f"checkpoint-epoch-{epoch + 1}"
            save_sentence_transformer_checkpoint(
                ckpt_dir, model.module if distributed else model, tokenizer, args.max_length
            )

    if distributed:
        dist.barrier()

    if _is_main_process():
        best_dir = output_root / "best"
        if best_dir.exists() and args.save_best_to_root:
            for item in best_dir.iterdir():
                dest = output_root / item.name
                if item.is_dir():
                    if dest.exists():
                        shutil.rmtree(dest)
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
            if not args.save_epoch_checkpoints:
                shutil.rmtree(best_dir, ignore_errors=True)
            print(f"Best checkpoint promoted to: {output_root}")
        elif not holdout_texts:
            save_sentence_transformer_checkpoint(
                output_root, model.module if distributed else model, tokenizer, args.max_length
            )
            print(f"Final checkpoint saved: {output_root}")

    if distributed:
        dist.destroy_process_group()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--holdout_ratio", type=float, default=0.05)
    parser.add_argument("--model_name_or_path", default="VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")
    parser.add_argument("--output_dir", default="models/sup-simcse-phobert-hardneg")
    parser.add_argument("--pooler_type", choices=["cls", "cls_before_pooler", "mean"], default="cls")
    parser.add_argument("--segmenter", choices=["auto", "pyvi", "none"], default="auto")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--hard_negative_weight", type=float, default=2.0)
    parser.add_argument("--rel_margin", type=float, default=0.40)
    parser.add_argument("--margin_weight", type=float, default=0.5)
    parser.add_argument("--symmetric", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_best_to_root", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save_epoch_checkpoints", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())
