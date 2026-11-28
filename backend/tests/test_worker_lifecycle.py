import asyncio
import signal
import sys
import unittest
from queue import LifoQueue
from unittest.mock import AsyncMock, Mock, patch

import httpx
import torch

from backend.api import ModelQueue, app
from backend.chatterbox_pt_br import ChatterboxWorker


# A real subprocess exercises the same pipes, process exits and cancellation as uv.
ECHO_WORKER = """
import json, sys, time
print("READY", flush=True)
for request in sys.stdin:
    text = json.loads(request)["text"]
    if text == "slow":
        time.sleep(60)
    data = text.encode()
    sys.stdout.buffer.write(len(data).to_bytes(8, "big") + data)
    sys.stdout.buffer.flush()
"""


class WorkerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_restart_after_disconnect_and_idle_exit(self):
        worker = ChatterboxWorker(precision="int8")
        spawn = asyncio.create_subprocess_exec
        replacing = asyncio.Event()
        allow_restart = asyncio.Event()
        processes = []

        async def launch(*args, **kwargs):
            self.assertEqual(kwargs["env"]["CHATTERBOX_T3_PRECISION"], "int8")
            if processes:
                replacing.set()
                await allow_restart.wait()
            process = await spawn(sys.executable, "-c", ECHO_WORKER, **kwargs)
            processes.append(process)
            return process

        with patch("backend.chatterbox_pt_br.asyncio.create_subprocess_exec", side_effect=launch):
            try:
                async with asyncio.timeout(10):
                    await worker.start()
                    self.assertEqual(await worker.synthesize("first"), b"first")
                    self.assertEqual(len(processes), 1)
                    request = asyncio.create_task(worker.synthesize("slow"))
                    await asyncio.sleep(0)
                    self.assertTrue(worker.lock.locked())
                    request.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await request

                    await replacing.wait()
                    with self.assertRaises(ConnectionError):
                        await worker.synthesize("unavailable")

                    # Recovery of the isolated worker must leave Kokoro usable.
                    pipeline = Mock()
                    pipeline.g2p.return_value = ("ola", None)
                    pipeline.generate_from_tokens.return_value = [Mock(audio=torch.zeros(24))]
                    pool = LifoQueue()
                    pool.put_nowait(pipeline)
                    with (
                        patch.object(app.state, "chatterbox", worker, create=True),
                        patch.object(app.state, "pipelines", pool, create=True),
                        patch.object(app.state, "chatterbox_queue", ModelQueue(1, 1), create=True),
                        patch.object(app.state, "kokoro_queue", ModelQueue(1, 1), create=True),
                    ):
                        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                                     base_url="http://test") as client:
                            unavailable = await client.post("/speech", json={"provider": "chatterbox", "text": "Olá"})
                            self.assertEqual(unavailable.status_code, 503)
                            available = await client.post("/speech", json={"voice": "pf_dora", "text": "Olá"})
                            self.assertEqual(available.status_code, 200)

                    allow_restart.set()
                    while worker.process is None:
                        await asyncio.sleep(0.01)
                    self.assertEqual(await worker.synthesize("second"), b"second")
                    processes[1].send_signal(signal.SIGTERM)
                    while len(processes) < 3 or worker.process is not processes[2]:
                        await asyncio.sleep(0.01)
                    self.assertEqual(await worker.synthesize("third"), b"third")
            finally:
                await worker.close()
        self.assertTrue(all(process.returncode is not None for process in processes))

    async def test_worker_exit_before_ready_fails_api_startup(self):
        spawn = asyncio.create_subprocess_exec

        async def fail(*args, **kwargs):
            return await spawn(sys.executable, "-c", "raise SystemExit(3)", **kwargs)

        with (
            patch("backend.api.create_pipeline", return_value=Mock()),
            patch("backend.chatterbox_pt_br.asyncio.create_subprocess_exec", side_effect=fail),
            self.assertRaisesRegex(RuntimeError, "Chatterbox startup failed"),
        ):
            async with app.router.lifespan_context(app):
                self.fail("startup succeeded with an unavailable worker")

    async def test_missing_kokoro_voice_fails_before_chatterbox_starts(self):
        pipeline = Mock()
        pipeline.load_voice.side_effect = FileNotFoundError("missing voice")
        worker = AsyncMock()
        with (
            patch("backend.api.create_pipeline", return_value=pipeline),
            patch("backend.api.ChatterboxWorker", return_value=worker),
            self.assertRaisesRegex(RuntimeError, "Kokoro startup failed: missing voice"),
        ):
            async with app.router.lifespan_context(app):
                self.fail("startup succeeded with a missing voice")
        worker.start.assert_not_awaited()
