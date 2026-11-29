import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from queue import LifoQueue
from threading import Event
from typing import Annotated, Literal, get_args

from anyio import to_thread
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from kokoro import KPipeline
from pydantic import BaseModel, StringConstraints

from .kokoro_pt_br import Voice, config, create_pipeline, synthesize


class ModelQueue:
    """Limit active and waiting conversions on the API event loop."""

    def __init__(self, concurrency: int, max_waiting: int):
        if max_waiting < 0:
            raise ValueError("The maximum number of waiting requests must be nonnegative")
        self.slots = asyncio.Semaphore(concurrency)
        self.capacity = concurrency + max_waiting
        self.admitted = 0

    async def run(self, convert: Callable[[], Awaitable[bytes]]) -> bytes:
        if self.admitted >= self.capacity:
            raise HTTPException(429, "Model queue is full. Try again later.")
        self.admitted += 1
        try:
            async with self.slots:
                return await convert()
        finally:
            self.admitted -= 1


@asynccontextmanager
async def lifespan(app: FastAPI):
    concurrency = config("KOKORO_MAX_CONCURRENT_REQUESTS", cast=int, default=3)
    if concurrency < 1:
        raise ValueError("KOKORO_MAX_CONCURRENT_REQUESTS must be at least 1")

    kokoro_queue = ModelQueue(concurrency, config("KOKORO_MAX_WAITING_REQUESTS", cast=int, default=4))
    pipelines: LifoQueue[KPipeline] = LifoQueue(maxsize=concurrency)
    def preload_kokoro():
        threads = config("KOKORO_CPU_THREADS", cast=int, default=2)
        if threads < 1:
            raise ValueError("KOKORO_CPU_THREADS must be at least 1")
        torch.set_num_threads(threads)
        model = None
        for _ in range(concurrency):
            pipeline = create_pipeline(model)
            model = pipeline.model
            for voice in get_args(Voice):
                pipeline.load_voice(voice)
            pipelines.put_nowait(pipeline)

    try:
        await to_thread.run_sync(preload_kokoro)
    except Exception as exc:
        raise RuntimeError(f"Kokoro startup failed: {exc}") from exc

    app.state.kokoro_queue = kokoro_queue
    app.state.pipelines = pipelines
    try:
        yield
    finally:
        del app.state.kokoro_queue
        del app.state.pipelines


app = FastAPI(title="Brazilian Portuguese text-to-speech", lifespan=lifespan)


class SpeechRequest(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    voice: Voice
    provider: Literal["kokoro"] = "kokoro"


class WavResponse(Response):
    media_type = "audio/wav"


async def generate_kokoro(payload: SpeechRequest, request: Request) -> bytes:
    stopped = Event()

    def check_connection():
        if stopped.is_set():
            raise HTTPException(499, "Client disconnected")

    pipelines = request.app.state.pipelines
    pipeline = pipelines.get_nowait()

    def convert():
        check_connection()
        return synthesize(payload.text, payload.voice, checkpoint=check_connection, pipeline=pipeline)

    work = asyncio.create_task(to_thread.run_sync(convert))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        # A running thread still owns its pipeline until it reaches a checkpoint.
        stopped.set()
        await asyncio.gather(work, return_exceptions=True)
        raise
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        pipelines.put_nowait(pipeline)


async def wait_for_disconnect(request: Request):
    while (await request.receive())["type"] != "http.disconnect":
        pass


@app.post("/speech", response_class=WavResponse)
async def generate_speech(payload: SpeechRequest, request: Request) -> WavResponse:
    queue = request.app.state.kokoro_queue
    if await request.is_disconnected():
        raise HTTPException(499, "Client disconnected")
    synthesis = asyncio.create_task(queue.run(lambda: generate_kokoro(payload, request)))
    disconnect = asyncio.create_task(wait_for_disconnect(request))
    try:
        done, _ = await asyncio.wait((synthesis, disconnect), return_when=asyncio.FIRST_COMPLETED)
        if disconnect in done:
            await disconnect
            raise HTTPException(status_code=499, detail="Client disconnected")
        return WavResponse(await synthesis)
    finally:
        disconnect.cancel()
        synthesis.cancel()
        await asyncio.gather(disconnect, synthesis, return_exceptions=True)
