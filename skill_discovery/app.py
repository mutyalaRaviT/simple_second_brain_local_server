"""
FastAPI application — Multi-Agent Skill Discovery System.

Run with:
    uvicorn skill_discovery.app:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from skill_discovery.api.routes import router

# Import agents to register their mock handlers
import skill_discovery.agents.opus_planner       # noqa: F401
import skill_discovery.agents.haiku_explorer      # noqa: F401
import skill_discovery.agents.sonnet_critic       # noqa: F401
import skill_discovery.agents.opus_spot_checker   # noqa: F401


app = FastAPI(
    title="Skill Discovery System",
    description="Multi-Agent Skill Discovery with S-Expression protocols",
    version="0.1.0",
)

app.include_router(router)

# Serve static files (visualization UI)
STATIC_DIR = Path(__file__).parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    """Serve the visualization UI."""
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Skill Discovery System", "docs": "/docs"}
