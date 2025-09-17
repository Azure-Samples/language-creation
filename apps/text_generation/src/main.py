"""
Main entry point for the Orchestrator real-time translation backend.

This FastAPI app provides endpoints for real-time audio and text translation using Azure OpenAI, Azure Communication Services, and Event Grid. It manages user sessions, WebSocket audio streaming, and ACS call automation events, and coordinates translation using the Command and Observer patterns.

Attributes:
    app (FastAPI): The FastAPI application instance.
    room_user_observer (RoomUserObserver): The main observer for user/room/call state.

"""

import os
import time
import psutil

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer
from starlette.middleware.cors import CORSMiddleware

from src import __app__, __author__, __version__, logger
from .blob import save_upload_to_temp, make_blob_uploader


tags_metadata: list[dict] = [
    {
        "name": "Real-Time Translation",
        "description": "Endpoints for real-time audio and text translation using Azure OpenAI, Azure Communication Services (ACS), and Event Grid. Includes WebSocket streaming, session management, and translation orchestration.",
    },
    {
        "name": "Sessions",
        "description": "Session and user management for translation and communication rooms.",
    },
    {
        "name": "Health",
        "description": "Health check and monitoring endpoints for the orchestrator backend.",
    },
    {
        "name": "Admin",
        "description": "Administrative and utility endpoints for orchestration and diagnostics.",
    },
]


description: str = """
Orchestrator backend for real-time translation and transcription.

This FastAPI application coordinates live audio and text translation workflows using Azure services:
- Azure Communication Services (ACS) for call and WebSocket audio streaming.
- Azure OpenAI for translation, generation and conversation orchestration.
- Event Grid for inbound call and callback event delivery.

Features:
- Low-latency audio streaming and WebSocket-based real-time translation.
- Session and room management with lifecycle hooks for users and calls.
- Endpoints for health, admin, diagnostics, and ACS callback handling.
- Extensible orchestration to plug different translation pipelines and models.
- Intended for secure, observable deployments with integration points for authentication, logging, and metrics.
"""

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")
app = FastAPI(
    title=__app__,
    version=__version__
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/")
async def health_check(request: Request):
    """Health check endpoint with Azure-recommended metrics.

    Args:
        request (Request): The incoming HTTP request.

    Returns:
        SuccessMessage: Health and status metrics for the app.
    """
    client_host = request.client.host if request.client else "unknown"
    logger.info("Health check endpoint called from %s", client_host)
    memory_usage = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024

    return JSONResponse(
        content={
            "title": "App Running",
            "message": "App up and running. Check content for details",
            "metadata": {
                "timestamp": time.time(),
                "memory_mb": round(memory_usage, 2),
                "version": __version__
            }
        },
        status_code=200
    )


@app.post("/upload-file")
async def upload_file_to_blob(file: UploadFile = File(...)):
    """Upload a single PDF (or any file) to blob storage using language/type folders.

    The file is temporarily saved on disk and handed to `BlobStorageUploader.upload_pdf`.

    Returns:
        JSON with the uploaded blob path.
    """
    uploader = make_blob_uploader()
    tmp_path = save_upload_to_temp(file)
    try:
        blob_path = uploader.upload_pdf(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
    return JSONResponse(content={"uploaded": [blob_path]}, status_code=201)


@app.post("/incoming-call")
async def incoming_call_handler(request: Request):
    """Handle incoming ACS call events from Event Grid.

    Args:
        request (Request): The incoming HTTP request with Event Grid payload.

    Returns:
        SuccessMessage: Result of call handling or subscription validation.
    """

    data = await request.json()
    room_user_observer = app.state.room_user_observer
    for event_dict in data:
        result = await room_user_observer.handle_incoming_call(event_dict)
        if result and "validationResponse" in result:
            return JSONResponse(
                content={
                    "validationResponse": result["validationResponse"]
                },
                status_code=200
            )
    return JSONResponse(
        content={
            "title": "Incoming call handler",
            "message": "Incoming call event processed successfully"
        },
        status_code=201
    )


@app.post("/callbacks/{contextId}")
async def callbacks(request: Request):
    """Handle ACS callback events (CallConnected, MediaStreamingStarted, etc).

    Args:
        request (Request): The incoming HTTP request with callback events.

    Returns:
        SuccessMessage: Result of callback event handling.
    """
    data = await request.json()
    room_user_observer = request.app.state.room_user_observer
    for event in data:
        await room_user_observer.handle_callback_event(event)
    return JSONResponse(
        content={
            "title": "Incoming call handler",
            "message": "Incoming call event processed successfully"
        },
        status_code=200
    )
