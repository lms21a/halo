"""A split must preserve the token stream, document positions and every shifted label."""

import pytest
import torch
from torch.nn.functional import pad

from scripts.benchmarks.lfm3.packed_rows import pieces


@pytest.mark.parametrize("lengths,expected", [([301], [301]), ([17, 124, 163], [141, 163]), ([128, 128], [128, 128])])
def test_document_split(lengths, expected):
    pos = torch.cat([torch.arange(length) for length in lengths])[None, :]
    ids = torch.arange(pos.numel()).reshape_as(pos)
    labels = ids.masked_fill(pos == 0, -100)
    labels[:, ::11] = -100
    split = list(pieces((ids, pos, labels)))
    assert [n for _, _, _, n in split] == expected
    shifted = []
    for tokens, positions, targets, n in split:
        assert tokens.numel() % 128 == 0 and positions[0, 0] == 0
        assert (targets[:, n:] == -100).all()
        assert torch.equal(positions[:, n:], torch.arange(tokens.numel() - n)[None, :])
        shifted.append(pad(targets[:, 1:], (0, 1), value=-100)[:, :n])
    assert torch.equal(torch.cat([t[:, :n] for t, _, _, n in split], 1), ids)
    assert torch.equal(torch.cat([p[:, :n] for _, p, _, n in split], 1), pos)
    assert torch.equal(torch.cat(shifted, 1), pad(labels[:, 1:], (0, 1), value=-100))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
