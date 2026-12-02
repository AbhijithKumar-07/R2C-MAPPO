"""
Database Configuration and Session Management.
Supports PostgreSQL with transparent SQLite fallback for portable local execution.
"""

import os
from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker, scoped_session

# Database URL: defaults to local SQLite if POSTGRES_URL environment variable is not set
DATABASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_SQLITE_PATH = DATABASE_DIR / "experiments.db"

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_SQLITE_PATH}")

# Connect args needed for SQLite thread concurrency
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    echo=False,
    pool_pre_ping=True
)

SessionLocal = scoped_session(
    sessionmaker(autocommit=False, autoflush=False, bind=engine)
)

Base = declarative_base()


def get_db():
    """Dependency provider for FastAPI route handlers."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Creates all database tables defined in models."""
    from backend.app.db import models  # Ensure models are imported
    Base.metadata.create_all(bind=engine)
