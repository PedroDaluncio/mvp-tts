import unittest
from threading import Barrier
from unittest.mock import AsyncMock, Mock, call, patch

import anyio
import httpx
import torch

from backend.api import app


class SpeechConcurrencyTests(unittest.TestCase):
    def test_two_requests_reach_separate_models_at_the_same_time(self):
        both_running = Barrier(2, timeout=5)

        def generate(chunk, voice):
            both_running.wait()
            return [Mock(audio=torch.zeros(24))]

        models = [Mock(), Mock()]
        for model in models:
            model.g2p.return_value = ("ola", None)
            model.generate_from_tokens.side_effect = generate

        async def post_both():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                async def post(voice):
                    response = await client.post("/speech", json={"text": "Olá", "voice": voice})
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(response.content.startswith(b"RIFF"))

                async with anyio.create_task_group() as group:
                    group.start_soon(post, "pf_dora")
                    group.start_soon(post, "pm_alex")

        async def exercise_lifespan():
            async with app.router.lifespan_context(app):
                self.assertEqual(factory.call_count, 2)
                worker.start.assert_awaited_once()
                for model in models:
                    self.assertEqual(model.load_voice.call_args_list,
                                     [call("pf_dora"), call("pm_alex"), call("pm_santa")])
                await post_both()
                for model in models:
                    model.generate_from_tokens.assert_called_once()
                await post_both()
                self.assertEqual(app.state.pipelines.qsize(), 2)
                self.assertEqual(factory.call_count, 2)

        worker = AsyncMock()
        with (
            patch("backend.api.config", return_value=2),
            patch("backend.api.create_pipeline", side_effect=models) as factory,
            patch("backend.api.ChatterboxWorker", return_value=worker),
        ):
            anyio.run(exercise_lifespan)
            worker.close.assert_awaited_once()
