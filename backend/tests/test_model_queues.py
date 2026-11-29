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
        self.enterContext(patch.object(app.state, "kokoro_queue", self.kokoro_queue, create=True))
        self.client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
        ))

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
        with (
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
