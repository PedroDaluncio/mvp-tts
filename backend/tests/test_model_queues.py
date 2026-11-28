import asyncio
import json
import unittest
from queue import LifoQueue
from threading import Event
from unittest.mock import AsyncMock, Mock, patch

import httpx

from backend.api import ModelQueue, app


class ModelQueueTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.kokoro_queue = ModelQueue(1, 1)
        self.chatterbox_queue = ModelQueue(1, 1)
        for name, queue in (("kokoro_queue", self.kokoro_queue), ("chatterbox_queue", self.chatterbox_queue)):
            self.enterContext(patch.object(app.state, name, queue, create=True))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ))

    async def test_chatterbox_shares_capacity_before_reference_conversion(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def synthesize(text):
            started.set()
            await release.wait()
            return b"wav"

        def preset():
            return self.client.post("/speech", json={"provider": "chatterbox", "text": "Olá"})

        def custom():
            return self.client.post("/speech/chatterbox/custom", data={"text": "Olá"},
                                    files={"reference_audio": ("ref.wav", b"invalid")})

        worker = Mock(synthesize=synthesize)
        with (
            patch.object(app.state, "chatterbox", worker, create=True),
            patch("backend.api.run_process", new_callable=AsyncMock) as ffmpeg,
        ):
            ffmpeg.return_value.returncode = 1
            async with asyncio.timeout(5), asyncio.TaskGroup() as group:
                active = group.create_task(preset())
                await started.wait()
                waiting = group.create_task(custom())
                while self.chatterbox_queue.admitted < 2:
                    await asyncio.sleep(0)
                self.assertEqual((await preset()).status_code, 429)
                self.assertEqual((await custom()).status_code, 429)
                ffmpeg.assert_not_awaited()
                release.set()
            self.assertEqual(active.result().status_code, 200)
            self.assertEqual(waiting.result().status_code, 422)
            ffmpeg.assert_awaited_once()
            self.assertEqual(self.chatterbox_queue.admitted, 0)
            self.assertEqual((await preset()).status_code, 200)

    async def test_queued_kokoro_disconnect_releases_capacity_without_running(self):
        started = asyncio.Event()
        release = Event()
        loop = asyncio.get_running_loop()

        def synthesize(text, *args, **kwargs):
            loop.call_soon_threadsafe(started.set)
            self.assertTrue(release.wait(5))
            return b"wav"

        slots = LifoQueue()
        slots.put_nowait(Mock())
        payload = {"text": "Olá", "voice": "pf_dora"}
        messages = asyncio.Queue()
        messages.put_nowait({"type": "http.request", "body": json.dumps(payload).encode()})
        send = AsyncMock()
        worker = Mock(synthesize=AsyncMock(return_value=b"wav"))
        with (
            patch.object(app.state, "chatterbox", worker, create=True),
            patch.object(app.state, "pipelines", slots, create=True),
            patch("backend.api.synthesize", side_effect=synthesize) as generate,
        ):
            async with asyncio.timeout(5), asyncio.TaskGroup() as group:
                active = group.create_task(self.client.post("/speech", json=payload))
                try:
                    await started.wait()
                    queued = group.create_task(app({
                        "type": "http", "method": "POST", "path": "/speech", "query_string": b"",
                        "headers": [(b"content-type", b"application/json")],
                    }, messages.get, send))
                    while self.kokoro_queue.admitted < 2:
                        await asyncio.sleep(0)
                    self.assertEqual((await self.client.post("/speech", json=payload)).status_code, 429)
                    other = await self.client.post("/speech", json={"text": "Olá", "provider": "chatterbox"})
                    self.assertEqual(other.status_code, 200)
                    messages.put_nowait({"type": "http.disconnect"})
                    await queued
                    self.assertEqual(send.await_args_list[0].args[0]["status"], 499)
                    self.assertEqual(self.kokoro_queue.admitted, 1)
                    generate.assert_called_once()
                    next_request = group.create_task(self.client.post("/speech", json=payload))
                    while self.kokoro_queue.admitted < 2:
                        await asyncio.sleep(0)
                finally:
                    release.set()
            self.assertEqual(active.result().status_code, 200)
            self.assertEqual(next_request.result().status_code, 200)
            self.assertEqual(slots.qsize(), 1)
