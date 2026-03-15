"""
AstrologyBot — ADK Tool Functions (Container 6 / google-services)
Each function calls a Container 3 /tools/* endpoint and returns structured data.
ADK's FunctionTool wraps these so Gemini can call them by reasoning about the question.
ToolContext is used to read birth_profile_id from ADK session state automatically.
"""
import os
import logging
from typing import Optional

import httpx
from google.adk.tools.tool_context import ToolContext

log = logging.getLogger("google-services.tools")
AGENT_URL = os.getenv("AGENT_URL", "http://astrologybot-agent:8003")

# ── Shared HTTP client ────────────────────────────────────────────────────
_http: Optional[httpx.AsyncClient] = None

def _client() -> httpx.AsyncClient:
    global _http
    if _http is None or _http.is_closed:
        _http = httpx.AsyncClient(timeout=30.0)
    return _http


async def _get(path: str, params: dict = None) -> dict:
    try:
        resp = await _client().get(f"{AGENT_URL}{path}", params=params or {})
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as e:
        log.error(f"Tool GET {path} → {e.response.status_code}: {e.response.text[:200]}")
        return {"error": f"agent returned {e.response.status_code}", "path": path}
    except Exception as e:
        log.error(f"Tool GET {path} failed: {e}")
        return {"error": str(e), "path": path}


async def _post(path: str, body: dict) -> dict:
    try:
        resp = await _client().post(f"{AGENT_URL}{path}", json=body)
        resp.raise_for_status()
        return resp.json()
    except httpx.HTTPStatusError as e:
        log.error(f"Tool POST {path} → {e.response.status_code}: {e.response.text[:200]}")
        return {"error": f"agent returned {e.response.status_code}", "path": path}
    except Exception as e:
        log.error(f"Tool POST {path} failed: {e}")
        return {"error": str(e), "path": path}


# ══════════════════════════════════════════════════════════════════════════════
# TOOL FUNCTIONS
# Each has a clear docstring — ADK sends this to Gemini as the tool description.
# birth_profile_id is read from session state (set at session creation time).
# ══════════════════════════════════════════════════════════════════════════════

async def get_natal_chart(tool_context: ToolContext) -> dict:
    """Get the permanent natal birth chart for this person.
    Returns planet positions, house placements, yogas, dasha timeline, and ascendant.
    Call this first when you need to understand who this person is at their core.
    This data never changes — it is computed once from birth date, time, and place."""
    pid = tool_context.state.get("birth_profile_id")
    if not pid:
        return {"error": "birth_profile_id missing from session state"}
    return await _get(f"/tools/natal/{pid}")


async def get_temporal_context(
    tool_context: ToolContext,
    target_date: str = "",
) -> dict:
    """Get time-dependent context for this person on a specific date.
    Returns: current dasha period (life phase), planetary transits, numerology numbers, sade sati status.
    Args:
        target_date: ISO date like 2026-03-15. Leave empty for today.
    Use when the question is about what is happening right now or at a specific time."""
    pid = tool_context.state.get("birth_profile_id")
    if not pid:
        return {"error": "birth_profile_id missing from session state"}
    params = {"date": target_date} if target_date else {}
    return await _get(f"/tools/temporal/{pid}", params)


async def get_signals(
    tool_context: ToolContext,
    mode: str = "present",
    target_date: str = "",
) -> dict:
    """Get pre-scored life signals — the most relevant patterns active for this person.
    Args:
        mode: 'past' for questions about what was happening, 'present' for now, 'future' for upcoming
        target_date: ISO date like 2026-03-15. Leave empty for today.
    Returns signals grouped by life area: career, relationships, health, money, change, etc.
    Each signal has a topic, polarity (positive/negative/neutral), and timescale.
    Use this as the primary data source for most questions."""
    pid = tool_context.state.get("birth_profile_id")
    if not pid:
        return {"error": "birth_profile_id missing from session state"}
    params = {"mode": mode}
    if target_date:
        params["date"] = target_date
    return await _get(f"/tools/signals/{pid}", params)


async def get_personality(tool_context: ToolContext) -> dict:
    """Get core personality patterns from the natal birth chart.
    Returns: character traits, natural strengths, blind spots, relationship patterns, life path themes.
    Use when the person asks: who am I, what are my strengths, what are my weaknesses,
    why do I keep making the same mistakes, what is my purpose."""
    pid = tool_context.state.get("birth_profile_id")
    if not pid:
        return {"error": "birth_profile_id missing from session state"}
    return await _get(f"/tools/personality/{pid}")


async def get_monthly_plan(
    tool_context: ToolContext,
    month: int,
    year: int,
) -> dict:
    """Get the pre-scored monthly plan for a specific month.
    Args:
        month: 0-based index — 0 = January, 11 = December
        year: 4-digit year like 2026
    Returns structured plan with theme, helps, watch, focus fields for future months,
    or theme, what_was_active, what_felt_difficult, what_it_was_teaching for past months."""
    pid = tool_context.state.get("birth_profile_id")
    if not pid:
        return {"error": "birth_profile_id missing from session state"}
    return await _get(f"/tools/monthly/{pid}", {"month": month, "year": year})


async def get_overview_plan(
    tool_context: ToolContext,
    time_frame: str,
) -> dict:
    """Get the pre-scored overview plan for a time period.
    Args:
        time_frame: 'past' (last 1-2 years), 'present' (now), or 'future' (next 6-12 months)
    Returns: main_story, pressure_area, support_area, best_action, next_shift.
    Use for broad life readings covering multiple areas at once."""
    pid = tool_context.state.get("birth_profile_id")
    if not pid:
        return {"error": "birth_profile_id missing from session state"}
    return await _get(f"/tools/reading/{pid}", {"time_frame": time_frame})


async def search_astrology_books(
    tool_context: ToolContext,
    query: str,
    k: int = 3,
) -> list:
    """Search the astrology knowledge base for relevant guidance and wisdom.
    Args:
        query: Natural language query e.g. 'Saturn return career pressure' or 'relationship challenges Rahu'
        k: Number of passages to return (1-5, default 3)
    Use when the person's question needs deeper astrological context beyond what signals provide.
    Good for: timing questions, specific yogas, detailed life area analysis."""
    pid = tool_context.state.get("birth_profile_id")
    result = await _post("/tools/rag-search", {
        "query": query,
        "birth_profile_id": pid,
        "k": k,
    })
    return result if isinstance(result, list) else []


async def detect_user_intent(message: str) -> dict:
    """Detect what life area the user is asking about.
    Args:
        message: The user's exact message
    Returns: {intent: 'career' | 'love' | 'money' | 'health' | 'family' |
                       'stress' | 'education' | 'timing' | 'general'}
    Always call this FIRST for every chat message before deciding which other tools to use."""
    return await _post("/tools/intent", {"message": message})


async def load_past_readings(
    tool_context: ToolContext,
    limit: int = 3,
) -> list:
    """Load this person's recent reading history to avoid repeating the same insights.
    Args:
        limit: Number of past readings to load (default 3, max 5)
    Returns list of past responses with intent and date.
    Call this early in every chat to check what was already said — never repeat the same insight."""
    pid = tool_context.state.get("birth_profile_id")
    if not pid:
        return []
    result = await _get(f"/tools/past-readings/{pid}", {"limit": limit})
    return result if isinstance(result, list) else []
