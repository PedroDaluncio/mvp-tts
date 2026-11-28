"""Manage the isolated Python 3.10 Chatterbox inference process."""

import asyncio
import json
import logging
import os
import signal
from pathlib import Path


logger = logging.getLogger(__name__)


def kill_worker(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


class ChatterboxWorker:
    def __init__(self, precision: str = "fp32"):
        self.precision = precision
        self.lock = asyncio.Lock()
        self.process = None
        self.monitor = None

    async def _load(self):
        script = Path(__file__).with_name("chatterbox_worker.py")
        process = await asyncio.create_subprocess_exec(
            "uv", "run", "--script", str(script),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
            env={**os.environ, "CHATTERBOX_T3_PRECISION": self.precision},
        )
        try:
            if await process.stdout.readline() != b"READY\n":
                raise RuntimeError("Chatterbox exited before confirming model readiness")
        except BaseException:
            kill_worker(process)
            await process.communicate()
            raise
        self.process = process
        logger.info("Chatterbox model ready (pid %s)", process.pid)
        return process

    async def start(self):
        process = await self._load()
        self.monitor = asyncio.create_task(self._monitor(process))

    async def _monitor(self, process):
        while True:
            await process.wait()
            self.process = None
            logger.warning("Chatterbox exited with status %s; restarting", process.returncode)
            while True:
                try:
                    process = await self._load()
                    break
                except (OSError, RuntimeError) as exc:
                    logger.error("Chatterbox restart failed: %s", exc)
                    await asyncio.sleep(5)

    async def close(self):
        if self.monitor is not None:
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)
            self.monitor = None
        process = self.process
        self.process = None
        if process is not None:
            kill_worker(process)
            async with self.lock:
                await process.communicate()

    async def synthesize(self, text: str, reference: Path | None = None) -> bytes:
        process = self.process
        if process is None or process.returncode is not None:
            raise ConnectionError("Chatterbox is restarting")

        async with self.lock:
            if process is not self.process or process.returncode is not None:
                raise ConnectionError("Chatterbox is restarting")
            try:
                payload = {"text": text, "reference": str(reference) if reference else None}
                process.stdin.write(json.dumps(payload).encode() + b"\n")
                await process.stdin.drain()
                length = int.from_bytes(await process.stdout.readexactly(8), "big")
                return await process.stdout.readexactly(length)
            except (Exception, asyncio.CancelledError):
                if process is self.process:
                    self.process = None
                    kill_worker(process)
                    # Drain any partial WAV so the process waiter can finish.
                    await process.communicate()
                raise
