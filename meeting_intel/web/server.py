"""Local web app: pre-analysed meetings, file analysis and live transcription.

Run: uv run --group web python -m meeting_intel.web.server
"""

import asyncio
import base64
import functools
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request, UploadFile, WebSocket
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles
from numpy.typing import NDArray
from openai import OpenAI
from starlette.websockets import WebSocketDisconnect

from meeting_intel.streaming.chunker import quietest_cut
from meeting_intel.streaming.engine import ChunkTranscriber

STATIC = Path(__file__).parent / "static"
RATE = 16000
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
CHUNK_CHOICES = (2, 5, 10)
MIN_TAIL_SAMPLES = RATE // 5


def same_origin(origin: str | None, host: str | None) -> bool:
    """Reject other websites that try to use this server from the browser."""
    return origin is None or urlsplit(origin).netloc == host


@functools.cache
def chunk_transcriber() -> ChunkTranscriber:
    from meeting_intel.stt.parakeet_backend import ParakeetChunkTranscriber

    return ParakeetChunkTranscriber()


@functools.cache
def models() -> tuple[Any, Any]:
    from meeting_intel.diarization.sherpa_backend import SherpaDiarizer
    from meeting_intel.stt.registry import build_transcriber

    return build_transcriber("parakeet-v2"), SherpaDiarizer()


def analyse_file(content: bytes) -> dict[str, Any]:
    from meeting_intel.process import process, to_wav
    from meeting_intel.speech.tts import spoken_script, synthesize
    from meeting_intel.web.view import meeting_view

    with tempfile.TemporaryDirectory() as folder:
        # A fixed name: the uploaded file name is never used as a path.
        source = Path(folder) / "upload"
        source.write_bytes(content)
        wav = to_wav(source, Path(folder) / "meeting.wav")
        client = OpenAI()
        result = process(wav, *models(), client)
        record = result.extraction.record
        speech = synthesize(spoken_script(record), Path(folder) / "summary.mp3", client)
        view = meeting_view(result.words, result.turns, record, result.duration)
        encoded = base64.b64encode(speech.path.read_bytes()).decode()
        view["speech_data"] = f"data:audio/mpeg;base64,{encoded}"
    return view


def create_app(
    transcriber: Callable[[], ChunkTranscriber] = chunk_transcriber,
) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    busy = asyncio.Lock()

    @app.get("/api/health")
    def health() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/api/analyse")
    async def analyse(request: Request, file: UploadFile) -> dict[str, Any]:
        headers = request.headers
        if not same_origin(headers.get("origin"), headers.get("host")):
            raise HTTPException(403, "Cross-site request refused")
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The file is larger than 200 MB")
        async with busy:
            try:
                return await asyncio.to_thread(analyse_file, content)
            except ValueError as error:
                raise HTTPException(422, str(error)) from error

    @app.websocket("/api/live")
    async def live(socket: WebSocket, seconds: int = 5) -> None:
        headers = socket.headers
        if seconds not in CHUNK_CHOICES or not same_origin(
            headers.get("origin"), headers.get("host")
        ):
            await socket.close(code=1008)
            return
        await socket.accept()
        transcribe = await asyncio.to_thread(transcriber)
        await socket.send_json({"ready": True})
        buffer = np.zeros(0, dtype=np.float32)
        offset = 0

        async def emit(chunk: NDArray[np.float32]) -> None:
            words = await asyncio.to_thread(transcribe, chunk, offset / RATE)
            await socket.send_json({"text": " ".join(w.text for w in words)})

        try:
            while True:
                message = await socket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("text") == "stop":
                    break
                data = message.get("bytes") or b""
                samples = np.frombuffer(data[: len(data) // 4 * 4], dtype="<f4")
                buffer = np.concatenate([buffer, samples])
                while len(buffer) >= seconds * RATE:
                    cut = quietest_cut(buffer, 0, seconds * RATE, RATE)
                    await emit(buffer[:cut])
                    buffer, offset = buffer[cut:], offset + cut
            if len(buffer) >= MIN_TAIL_SAMPLES:
                await emit(buffer)
            await socket.send_json({"done": True})
            await socket.close()
        except WebSocketDisconnect:
            return

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def main() -> None:
    uvicorn.run(create_app(), host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
