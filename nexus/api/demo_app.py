"""
Demo entrypoint for NEXUS.

api/main.py cannot start: it imports api/routes.py, which imports names that do
not exist (retrieve_dense, retrieve_keyword, retrieve_hybrid). Rather than edit
his routes, the demo runs on this app, which mounts the chat pipeline and the
static page and leaves every original module untouched.

Run:  uvicorn api.demo_app:app --host 0.0.0.0 --port 7860
"""

import os

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from api.llm_retry import install as _install_retry

_install_retry()

from api.chat import router as chat_router
from db.neon import close_db, init_db

app = FastAPI(
    title="NEXUS demo",
    description="Agentic RAG over financial filings, with input and output guardrails",
    version="1.0.0-demo",
)

app.include_router(chat_router, prefix="/api/v1")

_STATIC = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=_STATIC), name="static")


@app.on_event("startup")
async def startup() -> None:
    await init_db()
    logger.info("NEXUS demo ready")


@app.on_event("shutdown")
async def shutdown() -> None:
    await close_db()


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "nexus-demo"}


@app.get("/")
async def index():
    return FileResponse(os.path.join(_STATIC, "index.html"))
