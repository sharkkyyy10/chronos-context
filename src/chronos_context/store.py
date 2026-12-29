"""The side store: originals of merged tokens, in half precision, compressed block by block.

A block holds the tokens of one sequence that lost their slots in one merge round."""

from __future__ import annotations

from collections import OrderedDict
from typing import Final

import numpy as np
import numpy.typing as npt
import torch
import zstandard
from torch import Tensor

LEVEL: Final = 1
OPEN_BLOCKS: Final = 4


class SideStore:
    """Keys and values of single tokens, addressed by (row, position).

    Every token is written at most once.
    """

    def __init__(self, rows: int, length: int, heads: int, head_dim: int) -> None:
        self.shape = (2, heads, head_dim)
        self.block = np.full((rows, length), -1, dtype=np.int32)
        self.offset = np.zeros((rows, length), dtype=np.int32)
        self.blocks: list[bytes] = []
        self.raw_bytes = 0
        self._pack = zstandard.ZstdCompressor(level=LEVEL)
        self._unpack = zstandard.ZstdDecompressor()
        self._open: OrderedDict[int, npt.NDArray[np.float16]] = OrderedDict()

    @property
    def stored_bytes(self) -> int:
        """Compressed size of everything stored."""
        return sum(map(len, self.blocks))

    def put(self, rows: Tensor, positions: Tensor, keys: Tensor, values: Tensor) -> None:
        """Store tokens; ``keys`` and ``values`` are (n, heads, head_dim). Known tokens are skipped."""
        r, p = rows.numpy(), positions.numpy()
        new = self.block[r, p] < 0
        if not new.any():
            return
        r, p = r[new], p[new]
        mask = torch.from_numpy(new)
        data = torch.stack((keys[mask], values[mask]), dim=1).to(torch.float16).numpy()
        for row in np.unique(r):
            mine = r == row
            block = data[mine]
            self.block[row, p[mine]] = len(self.blocks)
            self.offset[row, p[mine]] = np.arange(len(block))
            planes = block.reshape(-1).view(np.uint8).reshape(-1, 2).T  # low bytes, then high: packs better
            self.blocks.append(self._pack.compress(planes.tobytes()))
            self.raw_bytes += block.nbytes

    def _load(self, block: int) -> npt.NDArray[np.float16]:
        if block in self._open:
            self._open.move_to_end(block)
            return self._open[block]
        raw = np.frombuffer(self._unpack.decompress(self.blocks[block]), dtype=np.uint8)
        data = raw.reshape(2, -1).T.copy().reshape(-1).view(np.float16).reshape(-1, *self.shape)
        self._open[block] = data
        if len(self._open) > OPEN_BLOCKS:
            self._open.popitem(last=False)
        return data

    def get(self, row: int, positions: Tensor) -> tuple[Tensor, Tensor]:
        """Originals of ``positions`` in ``row``, each (n, heads, head_dim), in full precision again."""
        p = positions.numpy()
        blocks, offsets = self.block[row, p], self.offset[row, p]
        if (blocks < 0).any():
            raise KeyError(f"row {row}: a requested token was never stored")
        out = np.empty((len(p), *self.shape), dtype=np.float16)
        for b in np.unique(blocks):
            chosen = blocks == b
            out[chosen] = self._load(int(b))[offsets[chosen]]
        both = torch.from_numpy(out).float()
        return both[:, 0], both[:, 1]
