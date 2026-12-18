"""FastAPI application entrypoint."""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Load Neon only for the API, before the router initializes the database.
# Explicit deployment settings take precedence. The seeder stays separate.
load_dotenv(Path(__file__).resolve().parents[2] / ".env.local", override=False)

from app.routers.api import router as api_router

app = FastAPI(
    title="Bifacial PV Research API",
    description="Precomputed rear-irradiance reconstruction, power estimation, and uncertainty results.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        os.getenv("FRONTEND_URL", "https://bifacial.vercel.app").strip().rstrip("/"),
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
