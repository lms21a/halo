"""Pinned FineWeb-Edu packing and document-boundary splits for local LFM3 SFT."""

import hashlib
import math

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.nn.functional import pad
from transformers import AutoTokenizer

MODEL = "LiquidAI/LFM3-1.7B"
REV = "1da06bec6a819da10b54c67e5c90972b46d81871"
DATA = "HuggingFaceFW/fineweb-edu"
DATA_REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SHARD = "sample/10BT/000_00000.parquet"


def build_batches(snapshot, seq, steps, seed, *, local_files_only):
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=local_files_only)
    path = hf_hub_download(DATA, SHARD, revision=DATA_REV, repo_type="dataset", local_files_only=local_files_only)
    texts = next(pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"])).column(0).to_pylist()
    # Match the baseline bake's 2% test split and deterministic train ordering.
    order = np.random.default_rng(seed).permutation(len(texts))[math.ceil(0.02 * len(texts)) :]
    documents = tokenizer(
        [texts[i] for i in order if texts[i]], add_special_tokens=False, return_attention_mask=False
    )["input_ids"]
    tokens, starts = [], []
    needed = seq * steps
    for doc in documents:
        starts.append(len(tokens))
        tokens.extend(doc)
        tokens.append(tokenizer.eos_token_id)
        if len(tokens) >= needed:
            break
    if len(tokens) < needed:
        raise ValueError(f"Only {len(tokens)} source tokens for {needed} requested")
    ids = torch.tensor(tokens[:needed], dtype=torch.long)
    idx = torch.arange(needed)
    boundaries = torch.zeros(needed, dtype=torch.long)
    boundaries[starts] = idx[starts]
    boundaries[::seq] = idx[::seq]
    positions = idx - boundaries.cummax(0).values
    labels = ids.masked_fill(positions == 0, -100)
    if tokenizer.pad_token_id is not None:
        labels[ids == tokenizer.pad_token_id] = -100
    digest = hashlib.sha256()
    for t in (ids, positions, labels):
        digest.update(t.numpy().tobytes())
    tensors = [t.reshape(steps, 1, seq) for t in (ids, positions, labels)]
    return list(zip(*tensors, strict=True)), digest.hexdigest()


def pieces(tensors):
    ids, pos, labels = tensors
    n = ids.numel()
    bounds = (pos.flatten() == 0).nonzero().flatten().tolist()
    assert ids.shape == pos.shape == labels.shape == (1, n) and bounds[0] == 0
    cuts = [0, n]
    if len(bounds) > 1:
        cuts.insert(1, min(bounds[1:], key=lambda x: abs(2 * x - n)))
    for start, end in zip(cuts[:-1], cuts[1:], strict=True):
        assert int(pos[0, start]) == 0 and int(labels[0, start]) == -100
        length = end - start
        alignment = 128
        padded = (length + alignment - 1) // alignment * alignment
        k = padded - length
        chunk_ids = pad(ids[:, start:end], (0, k), value=0)
        chunk_labels = pad(labels[:, start:end], (0, k), value=-100)
        chunk_pos = torch.cat((pos[:, start:end], torch.arange(k).view(1, k)), dim=1)
        # The first padding token begins an isolated document.
        yield chunk_ids, chunk_pos, chunk_labels, length
