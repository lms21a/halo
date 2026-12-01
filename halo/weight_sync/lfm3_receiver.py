"""Actor-side c10d receives for a complete LFM3 policy update."""

from datetime import timedelta

import torch
import torch.distributed as dist

from halo.weight_sync.clients.base import GROUP_FORMATION_TIMEOUT_S
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S
from halo.weight_sync.transport.c10d_group import join_weight_update_group, release_weight_update_group


class LFM3WeightReceiver:
    def __init__(self, engine):
        self.engine = engine
        self.shapes = engine.expected_state_shapes()
        self.group_name = None
        self.group = None
        self.store = None
        self.pending = None
        self.healthy = True

    def join(self, *, master_address, master_port, world_size, rank_offset, group_name, backend):
        if self.group is not None:
            raise ValueError("Destroy the previous weight update group before joining another")
        if backend != "nccl" or not group_name or not 0 < rank_offset < world_size or not 0 < master_port < 65536:
            raise ValueError("Invalid NCCL group, rank, world size or rendezvous port")
        torch.cuda.set_device(self.engine.device)
        store = dist.TCPStore(
            master_address, master_port, world_size, False, timeout=timedelta(seconds=GROUP_FORMATION_TIMEOUT_S)
        )
        self.group = join_weight_update_group(store, group_name, world_size, rank_offset, CHUNK_SYNC_TIMEOUT_S)
        self.group_name, self.store = group_name, store

    def destroy(self, group_name):
        if self.group is not None and self.group_name == group_name:
            self.pending = None
            release_weight_update_group(self.group, destroy=True)
            self.group = self.group_name = self.store = None

    def begin(self):
        if self.group is None or self.pending is not None:
            raise ValueError("A fresh session requires an active group and a closed previous update")
        self.pending = {}

    def receive(self, *, names, dtypes, shapes, group_name, flush_cache=False):
        if self.pending is None or group_name != self.group_name:
            raise ValueError("Open a weight update on this group before declaring tensors")
        if len(set(names)) != len(names) or self.pending.keys() & set(names):
            raise ValueError("A weight update declared a parameter more than once")
        declared = list(zip(names, dtypes, shapes, strict=True))
        for name, dtype, shape in declared:
            # HF's dense gather normally omits the tied head. Some layouts emit both aliases.
            expected = self.shapes.get(name)
            if expected is None and name == "lm_head.weight" and self.engine.config.tie_word_embeddings:
                expected = self.shapes.get("model.embed_tokens.weight")
            if expected is None or tuple(shape) != tuple(expected) or dtype not in ("bfloat16", "float32"):
                raise ValueError(f"Unexpected LFM3 weight declaration for {name!r} ({dtype}, {shape})")
        for name, dtype, shape in declared:
            tensor = torch.empty(shape, dtype=getattr(torch, dtype), device=self.engine.device)
            dist.broadcast(tensor, src=0, group=self.group)
            self.pending[name] = tensor.cpu()

    def publish(self):
        if self.pending is None:
            raise ValueError("No LFM3 weight update is open")
        pending, self.pending = self.pending, None
        missing = self.shapes.keys() - pending.keys()
        if missing:
            raise ValueError(f"Incomplete LFM3 update, missing {len(missing)} weights including {min(missing)}")
        self.healthy = False
        self.engine.sync_from_state_dict(pending)
        self.healthy = True

    def discard(self):
        self.pending = None
