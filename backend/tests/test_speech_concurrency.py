import unittest
from threading import Barrier
from unittest.mock import Mock, call, patch

import anyio
import httpx
import torch

from backend.api import app


class SpeechConcurrencyTests(unittest.TestCase):
    def test_three_requests_share_one_model_at_the_same_time(self):
        all_running = Barrier(3, timeout=5)

        def generate(chunk, voice):
            all_running.wait()
            return [Mock(audio=torch.zeros(24))]

        shared_model = Mock(side_effect=generate)
        pipelines = [Mock(model=shared_model) for _ in range(3)]
        for pipeline in pipelines:
            pipeline.g2p.return_value = ("ola", None)
            pipeline.generate_from_tokens.side_effect = shared_model

        async def post_all():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                async def post(voice):
                    response = await client.post("/speech", json={"text": "Olá", "voice": voice})
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(response.content.startswith(b"RIFF"))

                async with anyio.create_task_group() as group:
                    group.start_soon(post, "pf_dora")
                    group.start_soon(post, "pm_alex")
                    group.start_soon(post, "pm_santa")

        async def exercise_lifespan():
            async with app.router.lifespan_context(app):
                self.assertEqual(factory.call_args_list, [call(None), call(shared_model), call(shared_model)])
                for pipeline in pipelines:
                    self.assertEqual(pipeline.load_voice.call_args_list,
                                     [call("pf_dora"), call("pm_alex"), call("pm_santa")])
                await post_all()
                for pipeline in pipelines:
                    pipeline.generate_from_tokens.assert_called_once()
                await post_all()
                self.assertEqual(shared_model.call_count, 6)
                self.assertEqual(app.state.pipelines.qsize(), 3)
                self.assertEqual(factory.call_count, 3)

        with (
            patch("backend.api.config", side_effect=lambda key, *, default, **kwargs: default),
            patch("backend.api.create_pipeline", side_effect=pipelines) as factory,
        ):
            anyio.run(exercise_lifespan)
