"""Minimal FastAPI application for the Team 1 scaffold."""

from fastapi import FastAPI


app = FastAPI(title="Oil Spill Forensics API")


@app.get("/health")
def health() -> dict[str, str]:
    """Report availability of the Team 1 repository scaffold."""

    return {"status": "ok", "component": "team1-scaffold"}
