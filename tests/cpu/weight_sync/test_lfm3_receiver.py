"""LFM3 actor transactions validate complete updates before publishing a new policy."""

from types import SimpleNamespace

import pytest
import torch

from halo.inference.lfm3_protocol import LFM3_PROTOCOL
from halo.weight_sync.clients.lfm3 import LFM3WeightSyncClient
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.lfm3_receiver import LFM3WeightReceiver


class Actor:
    config = SimpleNamespace(tie_word_embeddings=False)
    device = torch.device("cpu")

    def __init__(self):
        self.published = []

    def expected_state_shapes(self):
        return {"first": (2,), "last": (1,)}

    def sync_from_state_dict(self, state):
        self.published.append({k: v.clone() for k, v in state.items()})


def test_incomplete_and_duplicate_updates_cannot_replace_the_policy(monkeypatch):
    engine = Actor()
    receiver = LFM3WeightReceiver(engine)
    receiver.group, receiver.group_name = object(), "training"
    monkeypatch.setattr(torch.distributed, "broadcast", lambda tensor, src, group: tensor.fill_(9))
    receiver.begin()
    with pytest.raises(ValueError, match="Open a weight update on this group"):
        receiver.receive(names=[], shapes=[], dtypes=[], group_name="another-run")
    bad = {"names": ["first"], "shapes": [[1]], "dtypes": ["bfloat16"], "group_name": "training"}
    with pytest.raises(ValueError, match="declaration"):
        receiver.receive(**bad)
    assert receiver.pending == {}
    chunk = {**bad, "shapes": [[2]]}
    receiver.receive(**chunk)
    with pytest.raises(ValueError, match="more than once"):
        receiver.receive(**chunk)
    with pytest.raises(ValueError, match="Incomplete"):
        receiver.publish()
    assert receiver.healthy and not engine.published
    receiver.begin()
    receiver.receive(**chunk)
    receiver.receive(names=["last"], shapes=[[1]], dtypes=["bfloat16"], group_name="training", flush_cache=True)
    assert not engine.published
    receiver.publish()
    assert engine.published[0]["first"].tolist() == [9, 9]
    assert engine.published[0]["last"].tolist() == [9]


def test_midpublication_failure_keeps_the_actor_unavailable(monkeypatch):
    receiver = LFM3WeightReceiver(Actor())
    receiver.pending = {"first": torch.zeros(2), "last": torch.zeros(1)}

    def fail(state):
        raise RuntimeError("device copy failed")

    monkeypatch.setattr(receiver.engine, "sync_from_state_dict", fail)
    with pytest.raises(RuntimeError, match="device copy failed"):
        receiver.publish()
    assert not receiver.healthy


def test_c10d_wire_compatibility_does_not_confuse_server_identity():
    native = {
        "protocol": LFM3_PROTOCOL,
        "model_type": "lfm3",
        "instance_id": "first",
        "weight_update_format": "hf_floating_point",
    }
    sglang = {"halo_patches": ["supported"]}
    assert LFM3WeightSyncClient._flags_in(native).toolkit_image
    assert not LFM3WeightSyncClient._flags_in(sglang).toolkit_image
    assert not SGLangWeightSyncClient._flags_in(native).toolkit_image
    assert not LFM3WeightSyncClient._flags_in({**native, "model_type": "lfm2"}).toolkit_image


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
