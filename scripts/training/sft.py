#!/usr/bin/env python
"""Distributed SFT (text or VLM): the model class follows the checkpoint, the data path the run."""

import logging
import queue
import threading
from collections import deque

import torch
from trl import SFTConfig

from halo.callbacks.generate_examples import GenerateExamplesCallback
from halo.callbacks.mtp import MtpAcceptanceGate
from halo.callbacks.token_mix_checkpoint import TokenMixCheckpointCallback
from halo.config_validation import reject_non_default_args
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import TREE_PACKING_FIELDS, SFTScriptArguments
from halo.data.collators.collator_rules import (
    evaluation_batch_size,
    has_dense_kernel_row_refusal,
    reject_context_parallel_packing,
    reject_multi_document_rows,
    resolve_multi_document_mode,
)
from halo.data.collators.factory import select_data_collator
from halo.data.collators.tree_packing import DataCollatorWithTreePacking
from halo.data.collators.vlm import PreprocessedVLMDataCollator
from halo.data.pipeline.coordinated_map import coordinated_map_and_filter, coordinated_pack, resolve_map_num_proc
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.pipeline.tree_rows import prepare_tree_dataset
from halo.data.preprocessed.metadata import (
    PreprocessedDatasetMetadata,
    load_preprocessed_metadata,
    verify_preprocessed_dataset,
)
from halo.data.sources.loading import load_datasets_auto
from halo.data.turn_markers import reject_unusable_response_marker, resolve_eos_token_ids
from halo.entrypoints.data_setup import (
    apply_vision_options,
    disable_trl_dataset_prep,
    load_script_datasets,
    load_token_sources,
    log_script_dataset_examples,
    prepare_chat_text_split,
    prepare_raw_vlm_split,
    reject_resume_from_a_token_run,
    reject_trl_dataset_prep_args,
    reject_unsupported_token_source_options,
    resolve_vlm_run,
    verify_token_sources_fit_model,
)
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
    plan_row_attention,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.kernels.lfm3.ada.rms_norm import install_packed_rms_norm
from halo.kernels.lfm3.attention_checkpoint import install_attention_checkpoint
from halo.kernels.lfm3.mlp_precision import configure_lfm3_matmul_workspace, install_mlp_precision
from halo.kernels.lfm3.packed_attention import install_joined_attention
from halo.kernels.lfm3.residual_norm import install_residual_norm
from halo.kernels.lfm3.short_conv import install_short_conv
from halo.model_loading.dtype import resolve_quantization_config, resolve_training_dtype
from halo.model_loading.liger.cross_entropy import configure_lfm3_loss_chunks, warm_packed_vocabulary
from halo.model_loading.parallel.loader import resolve_policy_attn_implementation
from halo.model_loading.parallel.model_source import probe_checkpoint
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.model_loading.parallel.whole_model import warm_tree_attention_kernels
from halo.model_loading.tokenizer_setup import mark_processor_rendered_rows
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.tree import (
    install_tree_attention,
    reject_unsupported_tree_attention,
    resolve_tree_full_form,
    resolve_tree_plan_options,
)
from halo.runtime.collectives import barrier
from halo.runtime.consensus import agree_probe_across_ranks
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer
from halo.trainers.sft_rules import (
    reject_unsupported_mtp_options,
    reject_unsupported_sft_data_options,
    reject_unsupported_tree_packing,
    reject_unsupported_vlm_sft_options,
    settle_mtp_balancing,
)

logger = logging.getLogger(__name__)


def _reject_empty_split(dataset, split: str, max_length: int) -> None:
    """COLLECTIVE: raise on a split the length filter emptied, before packing fails further from the cause; on a
    presharded corpus the length is per-rank, so the verdict is agreed and the raise lands on every rank at once."""
    if agree_probe_across_ranks(len(dataset) == 0, f"the {split} split", "split emptied by tokenization"):
        raise ValueError(
            f"All {split} rows were dropped after tokenization on at least one data-parallel rank: "
            f"every conversation exceeded max_length={max_length}. Increase max_length (e.g. for long "
            f"agent/tool traces) or use a dataset with shorter conversations."
        )


def _prepare_tree_rows(ds, args, sft_config, tokenizer, hf_config, generation_config, **processor_kwargs):
    """``processor_kwargs`` are the render and map arguments of the flat path."""
    reject_unusable_response_marker(
        tokenizer, args.assistant_message_template, args.train_on_completions_only, "tree packing"
    )
    ds = prepare_tree_dataset(
        ds,
        tokenizer,
        sft_config.max_length,
        share_markers=tuple(args.tree_share_markers),
        share_requires=args.tree_share_requires,
        eos_token_ids=resolve_eos_token_ids(tokenizer, hf_config, generation_config),
        assistant_message_template=args.assistant_message_template,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        **processor_kwargs,
    )
    return ds["train"], ds["test"]


def _prepare_raw_text_splits(ds, args, sft_config, tokenizer, hf_config, generation_config):
    """COLLECTIVE: ``(train, eval, generate)``, one chat-template tokenize as flat rows or trees, then the packing."""
    render_kwargs = text_render_kwargs(args)
    num_proc = resolve_map_num_proc(sft_config.dataset_num_proc)
    generate_dataset = None
    # Only for the examples callback, as the map tokenizes the whole test split; before the train map consumes it.
    if args.generate_eval_examples:
        generate_dataset = coordinated_map_and_filter(
            ds["test"],
            build_chat_row_processor(
                tokenizer=tokenizer,
                max_length=sft_config.max_length,
                add_generation_prompt=True,
                eos_token_ids=resolve_eos_token_ids(tokenizer, hf_config, generation_config),
                **render_kwargs,
            ),
            desc="Processing generate dataset",
            cache_key_extras={**render_kwargs, "add_generation_prompt": True},
            num_proc=num_proc,
        )
    if args.tree_packing:
        train_dataset, eval_dataset = _prepare_tree_rows(
            ds, args, sft_config, tokenizer, hf_config, generation_config, **render_kwargs, num_proc=num_proc
        )
    else:
        train_dataset, eval_dataset = prepare_chat_text_split(
            ds, tokenizer, args, sft_config, hf_config, generation_config, desc="Processing dataset"
        )
    _reject_empty_split(train_dataset, "training", sft_config.max_length)
    if sft_config.packing:
        pack = {"seq_length": sft_config.max_length, "strategy": sft_config.packing_strategy, "num_proc": num_proc}
        train_dataset = coordinated_pack(train_dataset, **pack, split="train")
        if sft_config.eval_packing is not False:
            _reject_empty_split(eval_dataset, "evaluation", sft_config.max_length)
            eval_dataset = coordinated_pack(eval_dataset, **pack, split="eval")
    return train_dataset, eval_dataset, generate_dataset


def _verify_metadata(metadata, args, sft_config, model_config, processing_class, eos_token_ids) -> None:
    verify_preprocessed_dataset(
        metadata,
        required_max_length=sft_config.max_length,
        required_model=model_config.model_name_or_path,
        required_train_on_completions_only=args.train_on_completions_only,
        render_args=args,
        required_packing=sft_config.packing,
        run_processing_class=processing_class,
        required_eos_token_ids=eos_token_ids,
    )


def _packs_rows(sft_config, metadata) -> bool:
    """A pre-processed corpus as it was baked, since offline-packed rows still need the packing collator's per-document
    position_ids; a raw one as ``packing`` says."""
    return metadata.packed if metadata is not None else sft_config.packing


def _flat_text_collator(
    args, sft_config, tokenizer, parallelism_config, hf_config, generation_config, *, packs_rows, masks_completions
):
    """The collator of flat text rows, packed or not."""
    # TRL's own setting outside CP: the full-sequence route then returns the collator TRL would build.
    pad_to_multiple_of = parallelism_config.cp_size if parallelism_config.is_cp_mode else sft_config.pad_to_multiple_of
    return select_data_collator(
        tokenizer=tokenizer,
        padding_free=sft_config.padding_free,
        packing=packs_rows,
        train_on_completions_only=masks_completions,
        assistant_message_template=args.assistant_message_template,
        pad_to_multiple_of=pad_to_multiple_of,
        use_context_parallel=parallelism_config.is_cp_mode,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        model_config=hf_config,
        generation_config=generation_config,
        per_device_train_batch_size=sft_config.per_device_train_batch_size,
        per_device_eval_batch_size=evaluation_batch_size(sft_config),
        keeps_packed_rows=parallelism_config.pp_size > 1,
        allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
        emit_varlen_one_document=True,
    )


def _prepare_text_data(
    ds,
    metadata: PreprocessedDatasetMetadata | None,
    args,
    sft_config,
    model_config,
    processing_class,
    tokenizer,
    parallelism_config,
    hf_config,
    generation_config,
):
    """Pre-processed splits as baked, or raw ones tokenized and packed; ``(train, eval, generate, collator)``."""
    if metadata is not None:
        _verify_metadata(
            metadata,
            args,
            sft_config,
            model_config,
            processing_class,
            resolve_eos_token_ids(tokenizer, hf_config, generation_config),
        )
        train_dataset, eval_dataset, generate_dataset = ds["train"], ds["test"], None
    else:
        train_dataset, eval_dataset, generate_dataset = _prepare_raw_text_splits(
            ds, args, sft_config, tokenizer, hf_config, generation_config
        )

    if args.tree_packing:
        if is_global_main_process():
            logger.info(f"Using DataCollatorWithTreePacking (full layers: {args.tree_full_attention})")
        collator = DataCollatorWithTreePacking(
            tokenizer, full_form=args.tree_full_attention, **resolve_tree_plan_options(hf_config)
        )
        return train_dataset, eval_dataset, generate_dataset, collator
    collator = _flat_text_collator(
        args,
        sft_config,
        tokenizer,
        parallelism_config,
        hf_config,
        generation_config,
        packs_rows=_packs_rows(sft_config, metadata),
        # Preprocessed labels are baked; re-masking a chunk whose marker landed in the previous chunk would drop
        # trained tokens.
        masks_completions=args.train_on_completions_only and metadata is None,
    )
    return train_dataset, eval_dataset, generate_dataset, collator


def _prepare_vlm_data(
    ds,
    metadata: PreprocessedDatasetMetadata | None,
    args,
    sft_config,
    model_config,
    processor,
    tokenizer,
    hf_config,
    generation_config,
):
    """The pre-processed splits as baked, or the raw VLM map; returns ``(train, eval, None, collator)``, since
    GenerateExamplesCallback needs tokenized input_ids."""
    if metadata is None:
        train_dataset, eval_dataset, collator = prepare_raw_vlm_split(
            ds,
            args,
            sft_config,
            processor,
            tokenizer,
            hf_config,
            generation_config,
            desc="Processing train/eval dataset",
        )
        return train_dataset, eval_dataset, None, collator
    _verify_metadata(
        metadata,
        args,
        sft_config,
        model_config,
        processor,
        resolve_eos_token_ids(tokenizer, hf_config, generation_config),
    )
    if not metadata.is_vlm:
        raise ValueError(f"Dataset at '{args.dataset}' is not a VLM preprocessed dataset.")
    collator = PreprocessedVLMDataCollator(tokenizer=tokenizer, max_length=sft_config.max_length)
    return ds["train"], ds["test"], None, collator


def _precompute_varlen_cpu(batch):
    """Precompute FA2 cu_seqlens, max_seqlen and conv seq_idx on CPU to avoid GPU->CPU syncs in forward."""
    if not isinstance(batch, dict):
        return None
    pos = batch.get("position_ids")
    if not isinstance(pos, torch.Tensor) or pos.device.type != "cpu" or pos.ndim != 2 or pos.size(0) != 1:
        return None
    tokens = pos.size(1)
    restarts = torch.diff(pos, prepend=pos[:, :1] - 1, dim=-1) != 1
    starts = torch.nonzero(restarts[0], as_tuple=False).flatten().to(torch.int32)
    cu_seqlens = torch.cat((starts.new_zeros(1), starts, starts.new_tensor([tokens])))
    max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    seq_idx = restarts.cumsum(-1).to(torch.int32) if starts.numel() > 0 else None
    am = batch.get("attention_mask")
    mask_all_ones = am is None or (isinstance(am, torch.Tensor) and am.ndim == 2 and bool(am.all()))
    return (tokens, cu_seqlens, max_seqlen, seq_idx, mask_all_ones)


class _PrefetchDataLoader:
    """Overlap single-process CPU collation with GPU compute via a one-batch background queue."""

    def __init__(self, loader, backbone=None):
        self._loader = loader
        self._backbone = backbone

    def __len__(self):
        return len(self._loader)

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def __iter__(self):
        sentinel = object()
        items: queue.Queue = queue.Queue(maxsize=1)
        stop = threading.Event()

        def produce():
            try:
                for batch in self._loader:
                    if stop.is_set():
                        break
                    meta = _precompute_varlen_cpu(batch) if self._backbone is not None else None
                    items.put((batch, meta))
            except BaseException as exc:
                items.put(exc)
            finally:
                items.put(sentinel)

        worker = threading.Thread(target=produce, daemon=True)
        worker.start()
        pending_queue = deque()
        if self._backbone is not None:
            self._backbone._halo_lfm3_pending_varlen = pending_queue
        try:
            while True:
                item = items.get()
                if item is sentinel:
                    break
                if isinstance(item, BaseException):
                    raise item
                batch, meta = item
                if self._backbone is not None:
                    pending_queue.append(meta)
                yield batch
        finally:
            if self._backbone is not None:
                self._backbone._halo_lfm3_pending_varlen = None
            stop.set()
            while not items.empty():
                items.get_nowait()
            worker.join(timeout=1.0)


def _install_fused_adamw_grad_clip(trainer) -> None:
    """Fold max_grad_norm scaling into PyTorch fused AdamW's grad_scale to skip the _foreach_mul_ pass."""
    original_create = trainer.create_optimizer

    def create_optimizer():
        opt = original_create()
        raw_opt = getattr(opt, "optimizer", opt)
        if (
            not isinstance(raw_opt, torch.optim.AdamW)
            or not raw_opt.defaults.get("fused", False)
            or trainer.accelerator.scaler is not None
        ):
            return opt
        orig_clip = trainer.accelerator.clip_grad_norm_
        pending = {"scale": None, "found_inf": None}

        def deferred_clip_grad_norm_(parameters, max_norm, norm_type=2):
            if norm_type != 2 or not (max_norm and 0 < max_norm < float("inf")):
                return orig_clip(parameters, max_norm, norm_type=norm_type)
            params = list(parameters.parameters()) if hasattr(parameters, "parameters") else list(parameters)
            grads = [p.grad for p in params if p.grad is not None]
            if not grads:
                return torch.tensor(0.0, device=trainer.args.device)
            norms = torch._foreach_norm(grads, dtype=torch.float32)
            total_norm = torch.linalg.vector_norm(torch.stack(norms))
            clip_coef = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
            pending["scale"] = (1.0 / clip_coef).to(torch.float32)
            pending["found_inf"] = (~torch.isfinite(total_norm)).to(torch.float32)
            return total_norm

        def pre_hook(optimizer, _args, _kwargs):
            if pending["scale"] is not None:
                optimizer.grad_scale = pending["scale"]
                optimizer.found_inf = pending["found_inf"]

        def post_hook(optimizer, _args, _kwargs):
            optimizer.grad_scale = None
            optimizer.found_inf = None
            pending["scale"] = None
            pending["found_inf"] = None

        trainer.accelerator.clip_grad_norm_ = deferred_clip_grad_norm_
        raw_opt.register_step_pre_hook(pre_hook)
        raw_opt.register_step_post_hook(post_hook)
        return opt

    trainer.create_optimizer = create_optimizer


def _install_cpu_batch_prefetch(trainer) -> None:
    """Wrap the CPU base dataloader in a 1-batch prefetcher when dataloader_num_workers is zero."""
    original = trainer.get_train_dataloader
    backbone = getattr(trainer.model, "model", None)

    def get_train_dataloader():
        loader = original()
        if hasattr(loader, "base_dataloader"):
            loader.base_dataloader = _PrefetchDataLoader(loader.base_dataloader, backbone=backbone)
            return loader
        return _PrefetchDataLoader(loader, backbone=backbone)

    trainer.get_train_dataloader = get_train_dataloader


def main():
    args, sft_config, model_config, dist_args = parse_script_args(
        SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )

    args.configure_lfm3_nvfp4(sft_config)
    if args.lfm3_precision == "nvfp4-backward" and not sft_config.full_determinism:
        configure_lfm3_matmul_workspace()
    reject_unsupported_sft_data_options(sft_config, dist_args)
    token_run = args.token_sources is not None
    if token_run:
        reject_unsupported_token_source_options(args, sft_config, dist_args)
    if args.tree_packing:
        reject_unsupported_tree_packing(args, sft_config, dist_args)
        # A tree row's plan segments the linear-attention layers of every family tree packing admits.
        reject_non_default_args("Halo SFT with tree_packing on", args, "allow_cross_document_linear_attention")
    else:
        reject_non_default_args("Halo SFT with tree_packing off", args, *TREE_PACKING_FIELDS)
    reject_trl_dataset_prep_args(
        "Halo SFT",
        sft_config,
        render_remedy="it renders conversation_field itself; tokenize a raw-text column offline with "
        "scripts/before_training/prepare_dataset.py --mode text",
    )

    # The modality names the run before the dataset exists. Pinned like the model load: hub `main`'s config can name
    # another modality than the commit this run trains.
    checkpoint_config, is_vlm_checkpoint = probe_checkpoint(
        model_config.model_name_or_path,
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    reject_unsupported_mtp_options(args, sft_config, model_config, dist_args, checkpoint_config)
    settle_mtp_balancing(args)
    sinks_policy = SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks)
    rows_plan = {
        "sinks_policy": sinks_policy,
        "padding_free": sft_config.padding_free,
        "checkpoint_config": checkpoint_config,
        "init_from_scratch": dist_args.init_from_scratch,
    }
    attn_default = plan_row_attention(model_config, sft_config, packing=sft_config.packing, **rows_plan).attn_default
    mode = resolve_multi_document_mode(packing=sft_config.packing, padding_free=sft_config.padding_free)
    # The backend the policy load resolves for rows as the packing flags shape them, read before the dataset and the
    # weights load; a config the probe could not read leaves the row checks to the collator factory after the load.
    planned_attn = None
    if mode is not None and checkpoint_config is not None:
        # Resolved only where a rule reads it, since the load resolves the backend again and repeats its warnings.
        if args.tree_packing or has_dense_kernel_row_refusal(
            checkpoint_config, padding_free=sft_config.padding_free, packing=sft_config.packing
        ):
            planned_attn = resolve_policy_attn_implementation(
                checkpoint_config,
                attn_default,
                resolve_training_dtype(sft_config),
                sinks_policy=sinks_policy,
                sinks_drawn=dist_args.init_from_scratch,
            )
        if not args.tree_packing:
            # The collator factory refuses the same rows, but only after the model load and the packing pass; the
            # FA4 varlen rule ran in plan_row_attention, on the backend the load keeps.
            reject_multi_document_rows(
                checkpoint_config,
                mode,
                attn_impl=planned_attn,
                allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
                keeps_packed_rows=dist_args.pipeline_parallel_size > 1,
                varlen_rows=False,
            )
    context = init_training_script(
        args,
        sft_config,
        model_config,
        dist_args,
        script_prefix=f"sft{'-vlm' if is_vlm_checkpoint and not args.text_only_model else ''}",
        trainer_cls=DistributedSFTTrainer,
        supports_init_from_scratch=True,
    )
    parallelism_config = context.parallelism_config
    if args.tree_packing:
        # Tree rows are packed text rows, never pre-processed, so the planned backend is the one the load makes.
        args.tree_full_attention = resolve_tree_full_form(checkpoint_config, planned_attn, args.tree_full_attention)
        reject_unsupported_tree_attention(
            checkpoint_config,
            planned_attn,
            args.tree_full_attention,
            lora_target_modules=model_config.lora_target_modules if model_config.use_peft else None,
            quantization_config=resolve_quantization_config(model_config, sft_config),
        )

    if token_run:
        # Before the model load, so a folder that cannot be read or a changed mix fails without paying for one.
        token_mix, token_eval = load_token_sources(
            args, sft_config, parallelism_config, resume_checkpoint=context.resume_checkpoint
        )
        ds, is_preprocessed, dataset_presharded = None, False, False
    else:
        reject_resume_from_a_token_run(context.resume_checkpoint)
        (ds, is_preprocessed), dataset_presharded = load_script_datasets(
            args, parallelism_config, loader=load_datasets_auto, conversation_field=args.conversation_field
        )
    if is_preprocessed:
        # Both splits are used as baked, so eval_packing has nothing to decide.
        reject_non_default_args("Halo SFT on a pre-processed dataset", sft_config, "eval_packing")
        # Baked images keep the geometry they were baked at.
        reject_non_default_args(
            "Halo SFT on a pre-processed dataset", args, "tree_packing", "min_pixels", "max_pixels"
        )

    # Before the model load, which needs the checkpoint's processor only for an image run: a multimodal checkpoint
    # carrying text-only rows is a text run, its model class unchanged.
    if token_run:
        # Token windows are text: a multimodal checkpoint trains them through its own class, as it does text rows.
        is_vlm = False
    else:
        is_vlm = resolve_vlm_run(
            args,
            model_config,
            ds,
            text_only_model=args.text_only_model,
            checkpoint_probe=(checkpoint_config, is_vlm_checkpoint),
        )
    if is_vlm:
        reject_unsupported_vlm_sft_options(args, sft_config, preprocessed=is_preprocessed)
        # Ahead of the load; the wrapper would refuse only at the first image batch.
        if parallelism_config.is_cp_mode:
            raise ValueError("SFT on image data does not support Context Parallelism: drop context_parallel_size.")
    metadata = load_preprocessed_metadata(args.dataset) if is_preprocessed else None
    reject_context_parallel_packing(
        packing=_packs_rows(sft_config, metadata), use_context_parallel=parallelism_config.is_cp_mode
    )
    if not (_packs_rows(sft_config, metadata) or sft_config.padding_free):
        reject_non_default_args("Halo SFT without multi-document rows", args, "allow_cross_document_linear_attention")
    if metadata is not None:
        attn_default = plan_row_attention(
            model_config, sft_config, packing=_packs_rows(sft_config, metadata), **rows_plan
        ).attn_default

    policy = load_policy_model(
        context,
        sft_config,
        model_config,
        args,
        vlm_run=is_vlm,
        attn_default=attn_default,
        init_from_scratch=dist_args.init_from_scratch,
        mtp_head=args.mtp_head_request,
    )
    model = policy.model
    if is_vlm:
        mark_processor_rendered_rows(policy.tokenizer)
    tokenizer = apply_max_length(sft_config, args, model, policy.tokenizer)
    if args.lfm3_loss_chunk_multiplier is not None:
        configure_lfm3_loss_chunks(model, args.lfm3_loss_chunk_multiplier)
    if (
        args.lfm3_precision is not None
        or args.lfm3_gated_conv
        or args.lfm3_checkpoint_attention
        or args.lfm3_fused_rms_norm
    ):
        if parallelism_config.world_size != 1 or model_config.use_peft or not _packs_rows(sft_config, metadata):
            raise ValueError("LFM3 learner options require full-parameter SFT with fixed-size packed rows on one GPU")
        if sft_config.gradient_checkpointing or args.gradient_checkpointing_plan != "off":
            raise ValueError("LFM3 learner options require whole-layer gradient checkpointing disabled")
        tokens = sft_config.max_length * sft_config.per_device_train_batch_size
        if args.lfm3_precision == "nvfp4-backward" and (
            not (8192 <= tokens <= 32768) or tokens % 128 or args.lfm3_loss_chunk_multiplier is None
        ):
            raise ValueError("nvfp4-backward requires 8K to 32K aligned tokens and fused LFM3 loss")
        if args.lfm3_fused_rms_norm:
            install_packed_rms_norm(model, tokens, fused_rows=args.lfm3_precision == "nvfp4-backward")
            if args.lfm3_precision == "nvfp4-backward" and torch.__version__.startswith("2.11."):
                install_joined_attention(model, tokens, deterministic=sft_config.full_determinism)
                install_residual_norm(model, tokens)
        if args.lfm3_gated_conv:
            install_short_conv(model, tokens, checkpoint_layers=args.lfm3_checkpoint_conv_layers)
        if args.lfm3_checkpoint_attention:
            install_attention_checkpoint(model)
        if args.lfm3_precision is not None:
            install_mlp_precision(
                model,
                args.lfm3_precision,
                tokens,
                retain_layers=args.lfm3_retain_mlp_layers,
                fused_gate_up=args.lfm3_fused_gate_up,
            )
            if args.lfm3_precision == "nvfp4-backward":
                warm_packed_vocabulary(model, tokens)
            logger.info("Installed LFM3 learner precision mode %s", args.lfm3_precision)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, is_vlm)

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=is_vlm)
    log_model_info(model, tokenizer)
    if args.tree_packing:
        install_tree_attention(model, args.tree_full_attention)
        warm_tree_attention_kernels(
            model, dtype=resolve_training_dtype(sft_config), full_form=args.tree_full_attention
        )

    if token_run:
        verify_token_sources_fit_model(
            token_mix, token_eval, model.config.get_text_config().vocab_size, tokenizer.name_or_path
        )
        train_dataset, eval_dataset, generate_dataset = token_mix, token_eval, None
        collator = _flat_text_collator(
            args,
            sft_config,
            tokenizer,
            parallelism_config,
            model.config,
            model.generation_config,
            packs_rows=True,
            masks_completions=False,
        )
    elif is_vlm:
        train_dataset, eval_dataset, generate_dataset, collator = _prepare_vlm_data(
            ds,
            metadata,
            args,
            sft_config,
            model_config,
            processing_class,
            tokenizer,
            model.config,
            model.generation_config,
        )
    else:
        train_dataset, eval_dataset, generate_dataset, collator = _prepare_text_data(
            ds,
            metadata,
            args,
            sft_config,
            model_config,
            processing_class,
            tokenizer,
            parallelism_config,
            model.config,
            model.generation_config,
        )

    log_script_dataset_examples(
        {"train": train_dataset, "test": eval_dataset, "generate": generate_dataset}, tokenizer, args, sft_config
    )

    generate_callback = GenerateExamplesCallback.from_config(args, sft_config, generate_dataset, tokenizer)
    if generate_callback is None and args.generate_eval_examples and is_global_main_process():
        logger.warning(
            "generate_eval_examples skipped: %s.",
            "not supported for VLM datasets" if is_vlm else "a pre-processed dataset carries no raw prompts",
        )
    callbacks = configure_balancing_and_build_callbacks(
        args,
        sft_config,
        model,
        context,
        generate_callback=generate_callback,
        packed_rows=_packs_rows(sft_config, metadata),
        multimodal_rows=is_vlm,
    )
    if token_run:
        callbacks.append(TokenMixCheckpointCallback(token_mix.fingerprint()))
    if args.gates_mtp_acceptance:
        # The baseline: a resume scores the head it restored too, and the gate reads the log's first reading.
        sft_config.eval_on_start = True
        callbacks.append(MtpAcceptanceGate(args.mtp_min_acceptance_gain))

    disable_trl_dataset_prep(sft_config)

    barrier()

    trainer = DistributedSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processing_class,
        peft_config=peft_config,
        data_collator=collator,
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    if (
        parallelism_config.world_size == 1
        and sft_config.dataloader_num_workers == 0
        and args.lfm3_precision == "nvfp4-backward"
    ):
        _install_cpu_batch_prefetch(trainer)
    if parallelism_config.world_size == 1 and args.lfm3_precision == "nvfp4-backward":
        _install_fused_adamw_grad_clip(trainer)
    run_trainer(trainer, context, method_name="SFT", extra_start_log=[f"modality: {'vlm' if is_vlm else 'text'}"])


if __name__ == "__main__":
    with_distributed_teardown(main)()
