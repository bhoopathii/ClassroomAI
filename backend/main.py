"""
ClassroomAI - FastAPI Application Server
Initializes database schema, mounts API routers, configures CORS, and exposes health telemetry.
"""

import os
import sys
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.connection import engine, Base
from backend.api import auth, students, classrooms, attendance, analytics
from backend.services.session_manager import session_manager

# Create all database tables automatically on startup
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="ClassroomAI Backend API",
    description="AI-powered Classroom Attendance & Behaviour Observation System",
    version="1.0.0"
)

# CORS configuration (set ALLOWED_ORIGINS="https://your-app.vercel.app" in production)
_raw_origins = os.getenv("ALLOWED_ORIGINS", "*").strip()
_cors_origins = [o.strip() for o in _raw_origins.split(",") if o.strip()] if _raw_origins != "*" else ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API Routers
app.include_router(auth.router, prefix="/api")
app.include_router(students.router, prefix="/api")
app.include_router(classrooms.router, prefix="/api")
app.include_router(attendance.router, prefix="/api")
app.include_router(analytics.router, prefix="/api")


@app.get("/")
def root():
    return {
        "system": "ClassroomAI Backend",
        "version": "1.0.0",
        "status": "HEALTHY",
        "docs_url": "/docs"
    }


@app.get("/health")
@app.get("/api/health")
def health_check():
    return {"status": "UP", "database": "CONNECTED"}


@app.on_event("shutdown")
def on_shutdown():
    session_manager.release_all_writers()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
