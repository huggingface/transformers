# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FastAPI app factory.
"""

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from ...utils import logging
from ...utils.import_utils import is_serve_available


if is_serve_available():
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse

if TYPE_CHECKING:
    from .chat_completion import ChatCompletionHandler
    from .completion import CompletionHandler
    from .response import ResponseHandler
    from .speech import SpeechHandler
    from .systemone import SystemOneHandler
    from .transcription import TranscriptionHandler

from .model_manager import ModelManager
from .utils import ApiKeyMiddleware, CancelOnDisconnect, EngineDeadError, RequestIdMiddleware


logger = logging.get_logger(__name__)


def build_server(
    model_manager: ModelManager,
    chat_handler: "ChatCompletionHandler",
    completion_handler: "CompletionHandler",
    response_handler: "ResponseHandler",
    transcription_handler: "TranscriptionHandler",
    speech_handler: "SpeechHandler",
    systemone_handler: "SystemOneHandler",
    enable_cors: bool = False,
    api_key: str | None = None,
) -> "FastAPI":
    """Build and return a configured FastAPI application.

    Args:
        model_manager: The models the server runs
        chat_handler: Handles `/v1/chat/completions` requests.
        response_handler: Handles `/v1/responses` requests.
        speech_handler: Handles `/v1/audio/speech` requests.
        systemone_handler: Handles `/v1/systemone` requests.
        enable_cors: If `True`, adds permissive CORS middleware (allow all origins).
        api_key: If set, requests other than `/health` and CORS preflights must send
            `Authorization: Bearer <api_key>`, otherwise they get a 401.

    Returns:
        A FastAPI app ready to be passed to uvicorn.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        model_manager.shutdown()

    app = FastAPI(lifespan=lifespan)

    # The request's fault: a model the server doesn't serve, a value it can't take (`generate`'s too)
    @app.exception_handler(ValueError)
    async def _bad_request_handler(_request: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(EngineDeadError)
    async def _engine_dead_handler(_request: Request, exc: EngineDeadError):
        return JSONResponse({"error": str(exc)}, status_code=503)

    # Before CORS, so that CORS wraps it and a 401 still carries the CORS headers a browser needs to read it
    if api_key:
        app.add_middleware(ApiKeyMiddleware, api_key=api_key)

    if enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
            # Lets browser clients read the format of `/v1/audio/speech` audio
            expose_headers=["X-Audio-Sample-Rate", "X-Audio-Channels"],
        )
        logger.warning_once("CORS allow origin is set to `*`. Not recommended for production.")

    # ---- Middleware ----

    app.add_middleware(RequestIdMiddleware)
    app.add_middleware(CancelOnDisconnect)

    # ---- Routes ----

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, body: dict):
        return await chat_handler.handle_request(body, request.state.request_id)

    @app.post("/v1/completions")
    async def completions(request: Request, body: dict):
        return await completion_handler.handle_request(body, request.state.request_id)

    @app.post("/v1/responses")
    async def responses(request: Request, body: dict):
        return await response_handler.handle_request(body, request.state.request_id)

    @app.post("/v1/systemone")
    async def systemone(request: Request, body: dict):
        return await systemone_handler.handle_request(body, request.state.request_id)

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request):
        return await transcription_handler.handle_request(request)

    @app.post("/v1/audio/speech")
    async def audio_speech(request: Request, body: dict):
        return await speech_handler.handle_request(body, request.state.request_id)

    @app.post("/load_model")
    async def load_model(body: dict):
        from fastapi import HTTPException

        model = body.get("model")
        if model is None:
            raise HTTPException(status_code=422, detail="Missing `model` field in the request body.")
        return StreamingResponse(
            model_manager.load_model_streaming(model),
            media_type="text/event-stream",
        )

    @app.post("/reset")
    def reset():
        model_manager.shutdown()
        return JSONResponse({"status": "ok"})

    @app.get("/v1/models")
    @app.options("/v1/models")
    def list_models():
        return JSONResponse({"object": "list", "data": model_manager.list_models()})

    @app.get("/health")
    def health():
        if model_manager.is_dead:
            return JSONResponse({"status": "unhealthy", "reason": "engine_dead"}, status_code=503)
        return JSONResponse({"status": "ok"})

    return app
