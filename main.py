"""
FastAPI service exposing yt-dlp metadata and direct media URLs.

Designed for lightweight deployment (e.g. Railway) with ffmpeg available
for muxing when yt-dlp requires it.
"""

from __future__ import annotations

import os
from typing import Any

import yt_dlp
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Comma-separated origins, or "*" for all. Browsers disallow credentials with
# wildcard origins; we disable credentials automatically in that case.
_CORS_ALLOW_ORIGINS_RAW = os.environ.get("CORS_ALLOW_ORIGINS", "*").strip()


def _parse_cors_origins(raw: str) -> list[str]:
    if raw.strip() == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="yt-dlp API",
    description="Extract video metadata and resolve direct stream URLs via yt-dlp.",
    version="1.0.0",
)

_cors_origins = _parse_cors_origins(_CORS_ALLOW_ORIGINS_RAW)
_cors_allow_credentials = _cors_origins != ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class InfoRequest(BaseModel):
    """Request body for POST /info."""

    url: str = Field(..., min_length=1, description="Page URL (YouTube or any yt-dlp extractor).")


class DirectUrlRequest(BaseModel):
    """Request body for POST /direct-url."""

    url: str = Field(..., min_length=1, description="Page URL (YouTube or any yt-dlp extractor).")
    quality: str | None = Field(
        default="best",
        description=(
            "yt-dlp format selector, e.g. 'best', 'bestaudio', 'bestvideo', "
            "'22', '18', 'bv*+ba/b'."
        ),
    )


class FormatInfo(BaseModel):
    """One row in the formats list for /info."""

    format_id: str | None = None
    ext: str | None = None
    protocol: str | None = None
    resolution: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    vcodec: str | None = None
    acodec: str | None = None
    abr: float | None = None
    vbr: float | None = None
    filesize: int | None = None
    filesize_approx: int | None = None
    tbr: float | None = None
    format_note: str | None = None
    language: str | None = None
    language_preference: int | None = None
    direct_url: str | None = Field(
        default=None,
        description="Direct media URL when yt-dlp exposes it for this format row.",
    )


class InfoResponse(BaseModel):
    """Normalized metadata response for POST /info."""

    id: str | None = None
    title: str | None = None
    description: str | None = None
    thumbnail: str | None = None
    duration: float | None = Field(default=None, description="Duration in seconds, if known.")
    webpage_url: str | None = None
    extractor: str | None = None
    formats: list[FormatInfo] = Field(default_factory=list)


class DirectUrlResponse(BaseModel):
    """Resolved stream URL(s) for POST /direct-url."""

    title: str | None = None
    format_id: str | None = None
    ext: str | None = None
    protocol: str | None = None
    resolution: str | None = None
    vcodec: str | None = None
    acodec: str | None = None
    direct_url: str | None = Field(
        default=None,
        description="Single direct URL when one stream satisfies the format selector.",
    )
    direct_urls: list[str] = Field(
        default_factory=list,
        description="All direct URLs (e.g. separate video+audio) when applicable.",
    )


# ---------------------------------------------------------------------------
# yt-dlp helpers
# ---------------------------------------------------------------------------

_BASE_YDL_OPTS: dict[str, Any] = {
    "quiet": True,
    "no_warnings": True,
    "noplaylist": True,
    "skip_download": True,
    "simulate": True,
}


def _pick_thumbnail(info: dict[str, Any]) -> str | None:
    """Prefer the largest thumbnail entry when a list is present."""
    thumbs = info.get("thumbnails")
    if isinstance(thumbs, list) and thumbs:
        best = max(
            thumbs,
            key=lambda t: (t.get("width") or 0) * (t.get("height") or 0),
        )
        return best.get("url") or info.get("thumbnail")
    return info.get("thumbnail")


def _format_resolution(fmt: dict[str, Any]) -> str | None:
    if fmt.get("resolution") and fmt["resolution"] not in ("audio only",):
        return fmt["resolution"]
    w, h = fmt.get("width"), fmt.get("height")
    if w and h:
        return f"{w}x{h}"
    return None


def _build_format_rows(info: dict[str, Any]) -> list[FormatInfo]:
    rows: list[FormatInfo] = []
    for fmt in info.get("formats") or []:
        if not isinstance(fmt, dict):
            continue
        rows.append(
            FormatInfo(
                format_id=fmt.get("format_id"),
                ext=fmt.get("ext"),
                protocol=fmt.get("protocol"),
                resolution=_format_resolution(fmt),
                width=fmt.get("width"),
                height=fmt.get("height"),
                fps=fmt.get("fps"),
                vcodec=fmt.get("vcodec"),
                acodec=fmt.get("acodec"),
                abr=fmt.get("abr"),
                vbr=fmt.get("vbr"),
                filesize=fmt.get("filesize"),
                filesize_approx=fmt.get("filesize_approx"),
                tbr=fmt.get("tbr"),
                format_note=fmt.get("format_note"),
                language=fmt.get("language"),
                language_preference=fmt.get("language_preference"),
                direct_url=fmt.get("url"),
            )
        )
    return rows


def _collect_direct_urls(info: dict[str, Any]) -> list[str]:
    """
    Collect playable URLs from yt-dlp's normalized info dict.

    Merged formats may expose a single `url`; DASH / separate streams use
    `requested_formats` with one URL per component.
    """
    urls: list[str] = []
    requested = info.get("requested_formats")
    if isinstance(requested, list) and requested:
        for part in requested:
            if isinstance(part, dict) and part.get("url"):
                urls.append(part["url"])
        return urls
    if info.get("url"):
        urls.append(info["url"])
    return urls


def _run_ytdlp(url: str, ydl_opts: dict[str, Any]) -> dict[str, Any]:
    """Run yt-dlp extraction; map errors to HTTP exceptions."""
    opts = {**_BASE_YDL_OPTS, **ydl_opts}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            return ydl.extract_info(url, download=False)
    except yt_dlp.utils.UnsupportedError as exc:
        raise HTTPException(status_code=400, detail=f"Unsupported URL: {exc}") from exc
    except yt_dlp.utils.ExtractorError as exc:
        raise HTTPException(status_code=400, detail=f"Extractor error: {exc}") from exc
    except yt_dlp.utils.UnavailableVideoError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except yt_dlp.utils.DownloadError as exc:
        raise HTTPException(status_code=502, detail=f"yt-dlp error: {exc}") from exc
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(status_code=500, detail="Unexpected server error.") from exc


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> dict[str, str]:
    """Simple health check for load balancers."""
    return {"status": "ok"}


@app.post("/info", response_model=InfoResponse)
def post_info(body: InfoRequest) -> InfoResponse:
    """
    Return title, thumbnail, duration, and available formats (with direct URLs
    when yt-dlp provides them for each row).
    """
    info = _run_ytdlp(body.url, {})
    if not isinstance(info, dict):
        raise HTTPException(status_code=502, detail="Unexpected extractor response.")

    return InfoResponse(
        id=info.get("id"),
        title=info.get("title"),
        description=info.get("description"),
        thumbnail=_pick_thumbnail(info),
        duration=float(info["duration"]) if info.get("duration") is not None else None,
        webpage_url=info.get("webpage_url"),
        extractor=info.get("extractor"),
        formats=_build_format_rows(info),
    )


@app.post("/direct-url", response_model=DirectUrlResponse)
def post_direct_url(body: DirectUrlRequest) -> DirectUrlResponse:
    """
    Resolve a direct playable URL for the given format selector.

    Uses yt-dlp's simulate mode (`simulate` + `skip_download`) so nothing
    is written to disk; ffmpeg is still available in the container if yt-dlp
    needs it for postprocessing in other configurations.
    """
    quality = (body.quality or "best").strip() or "best"
    info = _run_ytdlp(body.url, {"format": quality})
    if not isinstance(info, dict):
        raise HTTPException(status_code=502, detail="Unexpected extractor response.")

    urls = _collect_direct_urls(info)
    if not urls:
        raise HTTPException(
            status_code=404,
            detail="No direct URL could be resolved for this URL/format. "
            "Try another format selector or verify the video is playable.",
        )

    single = urls[0] if len(urls) == 1 else None
    return DirectUrlResponse(
        title=info.get("title"),
        format_id=info.get("format_id"),
        ext=info.get("ext"),
        protocol=info.get("protocol"),
        resolution=info.get("resolution"),
        vcodec=info.get("vcodec"),
        acodec=info.get("acodec"),
        direct_url=single,
        direct_urls=urls,
    )


# Local dev entrypoint (optional): `python main.py`
if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
