"""Batch concurrent native actor requests and drain active work before a policy refresh."""

import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial

from halo.inference.lfm3_protocol import SamplingOptions


@dataclass
class GenerationRequest:
    prompt: list[int]
    options: SamplingOptions
    seed: int
    result: asyncio.Future


class LFM3Batcher:
    def __init__(self, engine, max_batch_size: int):
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.paused = False
        self.pending = deque()
        self.changed = asyncio.Condition()
        self.device_lock = asyncio.Lock()
        self.device_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lfm3-actor")
        self.worker = None

    def start(self):
        self.worker = asyncio.create_task(self._serve())

    async def close(self):
        if self.worker is not None:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
        for request in self.pending:
            request.result.cancel()
        self.pending.clear()
        self.device_thread.shutdown(wait=True, cancel_futures=True)

    async def run_on_device(self, function, *args, **kwargs):
        async with self.device_lock:
            return await self._execute(function, *args, **kwargs)

    async def _execute(self, function, *args, **kwargs):
        # A disconnected HTTP client cannot cancel an NCCL receive or a running CUDA operation.
        # Hold the device lock until that operation exits, including when the waiter is cancelled.
        work = asyncio.get_running_loop().run_in_executor(self.device_thread, partial(function, *args, **kwargs))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            await work
            raise

    async def pause(self):
        async with self.changed:
            self.paused = True
        async with self.device_lock:
            pass

    async def resume(self):
        async with self.changed:
            self.paused = False
            self.changed.notify_all()

    async def score(self, prompt, completion):
        while True:
            async with self.changed:
                await self.changed.wait_for(lambda: not self.paused)
            async with self.device_lock:
                if not self.paused:
                    rows = await self._execute(self.engine.score_completions, [prompt], [completion])
                    return rows[0]

    async def generate(self, prompt, options, seed):
        result = asyncio.get_running_loop().create_future()
        async with self.changed:
            self.pending.append(GenerationRequest(prompt, options, seed, result))
            self.changed.notify_all()
        return await result

    async def _serve(self):
        while True:
            async with self.changed:
                await self.changed.wait_for(lambda: self.pending and not self.paused)
            async with self.device_lock:
                if self.paused:
                    continue
                batch = []
                options = self.pending[0].options
                while self.pending and self.pending[0].options == options and len(batch) < self.max_batch_size:
                    request = self.pending.popleft()
                    if not request.result.cancelled():
                        batch.append(request)
                if not batch:
                    continue
                generate = partial(
                    self.engine.generate_batch,
                    [request.prompt for request in batch],
                    seed=[request.seed for request in batch],
                    ignore_eos=True,
                    **asdict(options),
                )
                try:
                    rows = await self._execute(generate)
                    if len(rows) != len(batch):
                        raise RuntimeError("Native actor returned a different number of rows than it received")
                except asyncio.CancelledError:
                    for request in batch:
                        request.result.cancel()
                    raise
                except Exception as error:
                    for request in batch:
                        if not request.result.done():
                            request.result.set_exception(error)
                else:
                    for request, row in zip(batch, rows, strict=True):
                        if not request.result.done():
                            request.result.set_result(row)
