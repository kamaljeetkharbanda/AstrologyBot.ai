"""
AstrologyBot.ai — Google AI Services (Container 6)
Handles all Google Gemini integrations:
  1. Gemini Live  — real-time voice + camera palm reading (/ws/{birth_profile_id})
  2. Nano Banana  — AI-generated Vedic birth chart image (/birth-chart-image)
  3. ADK Chat     — conversational astrology advisor (/chat)
  4. ADK Reading  — past/present/future life readings (/reading)
  5. ADK Monthly  — monthly cosmic reading (/monthly)

Port: 8004
"""
import os
import json
import base64
import asyncio
import logging
import time
import uuid
from datetime import datetime
from typing import Optional

import httpx
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types

from prompts import build_kundli_prompt, build_live_guru_instruction

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
log = logging.getLogger("google-services")

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
GOOGLE_API_KEY      = os.getenv("GOOGLE_API_KEY", "")
AGENT_URL           = os.getenv("AGENT_URL", "http://astrologybot-agent:8003")
IMAGE_MODEL         = os.getenv("IMAGE_MODEL", "gemini-3-pro-image-preview")
LIVE_MODEL          = os.getenv("LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025")
VOICE_NAME          = os.getenv("VOICE_NAME", "Aoede")
GEMINI_MODEL        = os.getenv("GEMINI_MODEL", "gemini-3.1-pro-preview")
APP_NAME            = "astrologybot"

# Gemini client (for image generation + live API — NOT ADK)
gemini_client = None

def get_gemini_client():
    global gemini_client
    if not gemini_client:
        if not GOOGLE_API_KEY:
            raise HTTPException(status_code=500, detail="GOOGLE_API_KEY not configured")
        gemini_client = genai.Client(api_key=GOOGLE_API_KEY)
    return gemini_client

# Chart data cache — avoids re-fetching between image gen and live session
_chart_cache: dict = {}

# ─────────────────────────────────────────────────────────────────────────────
# Shared HTTP client for agent calls
# ─────────────────────────────────────────────────────────────────────────────
_http: Optional[httpx.AsyncClient] = None

def _agent_client() -> httpx.AsyncClient:
    global _http
    if _http is None or _http.is_closed:
        _http = httpx.AsyncClient(timeout=30.0)
    return _http

async def _save_reading(payload: dict) -> dict:
    """Persist a reading to the agent's DB via /readings/save."""
    try:
        resp = await _agent_client().post(f"{AGENT_URL}/readings/save", json=payload)
        return resp.json()
    except Exception as e:
        log.error(f"Failed to save reading: {e}")
        return {"reading_id": None}

# ─────────────────────────────────────────────────────────────────────────────
# Agent API — data fetchers (used by live session + image gen)
# ─────────────────────────────────────────────────────────────────────────────
async def fetch_chart_data(birth_profile_id: int) -> dict:
    if birth_profile_id in _chart_cache:
        log.info(f"Chart data from cache for profile {birth_profile_id}")
        return _chart_cache[birth_profile_id]
    async with httpx.AsyncClient(timeout=30.0) as http:
        try:
            resp = await http.get(f"{AGENT_URL}/chart-data/{birth_profile_id}")
            if resp.status_code == 200:
                data = resp.json()
                _chart_cache[birth_profile_id] = data
                log.info(f"Chart data fetched + cached for profile {birth_profile_id}")
                return data
        except Exception as e:
            log.warning(f"Chart data fetch failed: {e}")
    return {"planets": {}, "ascendant": {"sign": "unknown"}, "yogas": []}

async def fetch_birth_profile(birth_profile_id: int) -> dict:
    async with httpx.AsyncClient(timeout=30.0) as http:
        try:
            resp = await http.get(f"{AGENT_URL}/birth-profile-details/{birth_profile_id}")
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            log.warning(f"Birth profile fetch failed: {e}")
    return {}


# ═════════════════════════════════════════════════════════════════════════════
# FEATURE 1: NANO BANANA — Birth Chart Image Generation (UNCHANGED)
# ═════════════════════════════════════════════════════════════════════════════
async def generate_birth_chart_image(natal_data: dict, birth_profile: dict) -> dict:
    client = get_gemini_client()
    prompt = build_kundli_prompt(natal_data, birth_profile)
    log.info(f"Generating birth chart via {IMAGE_MODEL}")
    log.info(f"═══ NANO BANANA PROMPT ═══\n{prompt}\n═══ END ═══")
    try:
        response = await client.aio.models.generate_content(
            model=IMAGE_MODEL,
            contents=[prompt],
            config=types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"]),
        )
        for part in response.candidates[0].content.parts:
            if part.inline_data is not None:
                image_b64 = base64.b64encode(part.inline_data.data).decode("utf-8")
                mime_type = part.inline_data.mime_type or "image/png"
                log.info(f"Chart image generated: {len(image_b64)} bytes, {mime_type}")
                return {"image_base64": image_b64, "mime_type": mime_type}
            elif part.text:
                log.info(f"Model text: {part.text[:200]}")
        raise HTTPException(status_code=500, detail="No image in Gemini response")
    except HTTPException:
        raise
    except Exception as e:
        log.error(f"Image generation failed: {e}", exc_info=True)
        raise HTTPException(status_code=502, detail=f"Image generation failed: {str(e)}")


# ═════════════════════════════════════════════════════════════════════════════
# FEATURE 2: GEMINI LIVE — Real-time Palm Reading (UNCHANGED)
# ═════════════════════════════════════════════════════════════════════════════
async def run_live_session(websocket: WebSocket, birth_profile_id: int):
    log.info(f"WS connected: profile={birth_profile_id}")
    chart_data, birth_profile = await asyncio.gather(
        fetch_chart_data(birth_profile_id),
        fetch_birth_profile(birth_profile_id),
    )
    system_instruction = build_live_guru_instruction(chart_data, birth_profile)
    client = get_gemini_client()

    live_config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=types.Content(
            parts=[types.Part(text=system_instruction)],
            role="system",
        ),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    active = True
    stats = {"audio_in": 0, "video_in": 0, "audio_out": 0}

    try:
        async with client.aio.live.connect(model=LIVE_MODEL, config=live_config) as session:
            log.info(f"Gemini Live session established for profile={birth_profile_id}")
            await websocket.send_json({"type": "session_started"})

            async def client_to_gemini():
                nonlocal active
                try:
                    while active:
                        try:
                            raw = await asyncio.wait_for(websocket.receive_text(), timeout=300.0)
                        except asyncio.TimeoutError:
                            active = False; break
                        data = json.loads(raw)
                        msg_type = data.get("type")
                        if msg_type == "audio":
                            audio_bytes = base64.b64decode(data["data"])
                            await session.send_realtime_input(
                                audio=types.Blob(data=audio_bytes, mime_type="audio/pcm;rate=16000")
                            )
                            stats["audio_in"] += 1
                            if stats["audio_in"] % 100 == 1:
                                log.info(f"→ Gemini: audio #{stats['audio_in']} ({len(audio_bytes)}B)")
                        elif msg_type == "video":
                            video_bytes = base64.b64decode(data["data"])
                            await session.send_realtime_input(
                                video=types.Blob(data=video_bytes, mime_type="image/jpeg")
                            )
                            stats["video_in"] += 1
                            log.info(f"→ Gemini: video #{stats['video_in']} ({len(video_bytes)}B)")
                        elif msg_type == "text":
                            text = data.get("text", "")
                            if text:
                                await session.send_realtime_input(text=text)
                        elif msg_type == "end":
                            active = False; break
                except WebSocketDisconnect:
                    log.info("Browser disconnected")
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    log.error(f"client_to_gemini error: {e}", exc_info=True)
                finally:
                    active = False

            async def gemini_to_client():
                nonlocal active
                try:
                    while active:
                        async for response in session.receive():
                            if not active: return
                            sc = response.server_content
                            if sc:
                                if sc.model_turn and sc.model_turn.parts:
                                    for part in sc.model_turn.parts:
                                        if part.inline_data:
                                            b64 = base64.b64encode(part.inline_data.data).decode()
                                            await websocket.send_json({"type": "audio", "data": b64})
                                            stats["audio_out"] += 1
                                            if stats["audio_out"] % 20 == 1:
                                                log.info(f"← Browser: audio #{stats['audio_out']}")
                                if sc.input_transcription and sc.input_transcription.text:
                                    log.info(f"User: {sc.input_transcription.text[:100]}")
                                    await websocket.send_json({"type": "input_transcript", "text": sc.input_transcription.text})
                                if sc.output_transcription and sc.output_transcription.text:
                                    log.info(f"Guru: {sc.output_transcription.text[:100]}")
                                    await websocket.send_json({"type": "output_transcript", "text": sc.output_transcription.text})
                                if sc.turn_complete:
                                    log.info("=== TURN COMPLETE (staying alive for next turn) ===")
                                    await websocket.send_json({"type": "turn_complete"})
                                if sc.interrupted:
                                    await websocket.send_json({"type": "interrupted"})
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    if active:
                        log.error(f"gemini_to_client error: {e}", exc_info=True)
                finally:
                    active = False

            tasks = [
                asyncio.create_task(client_to_gemini(), name="c2g"),
                asyncio.create_task(gemini_to_client(), name="g2c"),
            ]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            active = False
            for t in pending:
                t.cancel()
                try: await t
                except (asyncio.CancelledError, Exception): pass
            for t in done:
                try: t.result()
                except (asyncio.CancelledError, Exception) as e:
                    log.warning(f"Task {t.get_name()} ended: {e}")
            log.info(f"Session ended: audio_in={stats['audio_in']}, video_in={stats['video_in']}, audio_out={stats['audio_out']}")

    except Exception as e:
        log.error(f"Gemini Live connection failed: {e}", exc_info=True)
        try: await websocket.send_json({"type": "error", "message": f"Session failed: {str(e)}"})
        except Exception: pass


# ═════════════════════════════════════════════════════════════════════════════
# ADK HELPERS — session management + event collection
# ═════════════════════════════════════════════════════════════════════════════

async def _get_or_create_adk_session(
    session_service,
    user_id_str: str,
    session_id: str,
    initial_state: dict,
):
    """Get existing ADK session or create a new one with initial state."""
    try:
        session = await session_service.get_session(
            app_name=APP_NAME,
            user_id=user_id_str,
            session_id=session_id,
        )
        if session:
            return session
    except Exception:
        pass
    return await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id_str,
        session_id=session_id,
        state=initial_state,
    )


async def _run_and_collect(runner, user_id_str: str, session_id: str, message_text: str) -> str:
    """Run an ADK runner and collect the final text response."""
    content = types.Content(role="user", parts=[types.Part(text=message_text)])
    final_text = ""
    async for event in runner.run_async(
        user_id=user_id_str,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response():
            if event.content and event.content.parts:
                final_text = "".join(
                    p.text for p in event.content.parts
                    if hasattr(p, "text") and p.text
                )
    return final_text


async def _get_session_state(session_service, user_id_str: str, session_id: str) -> dict:
    """Read current session state after an agent run."""
    try:
        session = await session_service.get_session(
            app_name=APP_NAME,
            user_id=user_id_str,
            session_id=session_id,
        )
        return dict(session.state) if session and session.state else {}
    except Exception:
        return {}


# ═════════════════════════════════════════════════════════════════════════════
# FASTAPI APP
# ═════════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title="AstrologyBot.ai — Google AI Services",
    description="Gemini Live palm reading + Nano Banana birth chart + ADK chat/reading/monthly",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request Models ────────────────────────────────────────────────────────────

class BirthChartImageRequest(BaseModel):
    birth_profile_id: int

class AIChatRequest(BaseModel):
    birth_profile_id: int
    message: str
    session_id: Optional[str] = None
    conversation_id: Optional[str] = None
    user_id: Optional[int] = None

class AIReadingRequest(BaseModel):
    birth_profile_id: int
    session_id: Optional[str] = None
    user_id: Optional[int] = None

class AIMonthlyRequest(BaseModel):
    birth_profile_id: int
    month: int           # 0-based: 0=Jan, 11=Dec
    year: int
    session_id: Optional[str] = None
    user_id: Optional[int] = None


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "image_model": IMAGE_MODEL,
        "live_model": LIVE_MODEL,
        "gemini_model": GEMINI_MODEL,
        "agent_url": AGENT_URL,
        "api_key_set": bool(GOOGLE_API_KEY),
    }


# ── Existing: Birth Chart Image ───────────────────────────────────────────────
@app.post("/birth-chart-image")
async def birth_chart_image(req: BirthChartImageRequest):
    natal_data, birth_profile = await asyncio.gather(
        fetch_chart_data(req.birth_profile_id),
        fetch_birth_profile(req.birth_profile_id),
    )
    if not birth_profile:
        raise HTTPException(status_code=404, detail="Birth profile not found")
    if not natal_data.get("planets"):
        raise HTTPException(status_code=404, detail="Chart data not found")
    return await generate_birth_chart_image(natal_data, birth_profile)


# ── Existing: Gemini Live WebSocket ──────────────────────────────────────────
@app.websocket("/ws/{birth_profile_id}")
async def websocket_endpoint(websocket: WebSocket, birth_profile_id: int):
    await websocket.accept()
    if not GOOGLE_API_KEY:
        await websocket.send_json({"type": "error", "message": "GOOGLE_API_KEY not configured"})
        await websocket.close()
        return
    await run_live_session(websocket, birth_profile_id)
    try: await websocket.close()
    except Exception: pass


# ═════════════════════════════════════════════════════════════════════════════
# NEW FEATURE 3: ADK CHAT — conversational astrology advisor
# ═════════════════════════════════════════════════════════════════════════════
@app.post("/chat")
async def ai_chat(req: AIChatRequest):
    """Conversational astrology Q&A powered by ADK + Gemini.
    Gemini reasons about which tools to call based on the question.
    Response matches the existing /chat format for gateway compatibility."""
    # Lazy import to avoid import errors if google-adk not installed
    from agent import chat_runner, session_service

    start = time.time()
    session_id  = req.session_id or str(uuid.uuid4())
    user_id_str = str(req.user_id) if req.user_id else "anonymous"

    # Create/get ADK session — birth_profile_id stored in state for tools to read
    await _get_or_create_adk_session(
        session_service, user_id_str, session_id,
        initial_state={
            "birth_profile_id": req.birth_profile_id,
            "user_id": req.user_id,
        },
    )

    # Run chat agent
    log.info(f"ADK chat: profile={req.birth_profile_id} session={session_id}")
    response_text = await _run_and_collect(chat_runner, user_id_str, session_id, req.message)

    # Read intent that agent stored in state (detect_user_intent tool stores it)
    state = await _get_session_state(session_service, user_id_str, session_id)
    intent = state.get("last_intent", "general")

    ms = int((time.time() - start) * 1000)
    log.info(f"ADK chat: done in {ms}ms intent={intent} chars={len(response_text)}")

    # Persist to agent DB
    saved = await _save_reading({
        "birth_profile_id": req.birth_profile_id,
        "session_id": session_id,
        "user_id": req.user_id,
        "reading_type": "guru_chat",
        "user_message": req.message,
        "intent": intent,
        "response": response_text,
        "processing_ms": ms,
    })

    return {
        "reading_id": saved.get("reading_id"),
        "response": response_text,
        "intent": intent,
        "processing_ms": ms,
        "session_id": session_id,
        "conversation_id": req.conversation_id,
    }


# ═════════════════════════════════════════════════════════════════════════════
# NEW FEATURE 4: ADK READING — past / present / future life reading
# Uses ParallelAgent — all 3 time frames computed concurrently
# ═════════════════════════════════════════════════════════════════════════════
@app.post("/reading")
async def ai_reading(req: AIReadingRequest):
    """Generate past + present + future life reading using ParallelAgent.
    All three readers run concurrently — 3x faster than sequential.
    Response matches the existing /initial-reading format for gateway compatibility."""
    from agent import reading_runner, session_service

    start = time.time()
    session_id  = req.session_id or str(uuid.uuid4())
    user_id_str = str(req.user_id) if req.user_id else "anonymous"

    await _get_or_create_adk_session(
        session_service, user_id_str, session_id,
        initial_state={"birth_profile_id": req.birth_profile_id, "user_id": req.user_id},
    )

    log.info(f"ADK reading (parallel): profile={req.birth_profile_id} session={session_id}")

    # Single trigger message — the ParallelAgent runs all 3 sub-agents concurrently
    await _run_and_collect(reading_runner, user_id_str, session_id, "Generate the full life reading.")

    # Each sub-agent stored its output in state via output_key
    state = await _get_session_state(session_service, user_id_str, session_id)
    past_text    = state.get("past_reading", "")
    present_text = state.get("present_reading", "")
    future_text  = state.get("future_reading", "")

    ms = int((time.time() - start) * 1000)
    log.info(f"ADK reading: done in {ms}ms (parallel 3x)")

    # Save each time frame separately so DB has full audit trail
    past_saved    = await _save_reading({"birth_profile_id": req.birth_profile_id, "session_id": session_id, "user_id": req.user_id, "reading_type": "initial", "time_frame": "past",    "intent": "general", "response": past_text,    "processing_ms": ms})
    present_saved = await _save_reading({"birth_profile_id": req.birth_profile_id, "session_id": session_id, "user_id": req.user_id, "reading_type": "initial", "time_frame": "present", "intent": "general", "response": present_text, "processing_ms": ms})
    future_saved  = await _save_reading({"birth_profile_id": req.birth_profile_id, "session_id": session_id, "user_id": req.user_id, "reading_type": "initial", "time_frame": "future",  "intent": "general", "response": future_text,  "processing_ms": ms})

    return {
        "session_id": session_id,
        "readings": {
            "past":    {"reading_id": past_saved.get("reading_id"),    "response": past_text,    "time_frame": "past"},
            "present": {"reading_id": present_saved.get("reading_id"), "response": present_text, "time_frame": "present"},
            "future":  {"reading_id": future_saved.get("reading_id"),  "response": future_text,  "time_frame": "future"},
        },
    }


# ═════════════════════════════════════════════════════════════════════════════
# NEW FEATURE 5: ADK MONTHLY — monthly cosmic reading
# Uses SequentialAgent — planner fetches data, writer formats it
# ═════════════════════════════════════════════════════════════════════════════
@app.post("/monthly")
async def ai_monthly(req: AIMonthlyRequest):
    """Monthly reading using SequentialAgent (MonthlyPlanner → MonthlyWriter).
    Step 1: Planner calls get_monthly_plan, stores JSON in state.
    Step 2: Writer reads {month_plan} from state, writes 4 clean bullets.
    Response matches the existing /monthly-reading format for gateway compatibility."""
    from agent import monthly_runner, session_service

    start = time.time()
    session_id  = req.session_id or str(uuid.uuid4())
    user_id_str = str(req.user_id) if req.user_id else "anonymous"

    await _get_or_create_adk_session(
        session_service, user_id_str, session_id,
        initial_state={
            "birth_profile_id": req.birth_profile_id,
            "user_id": req.user_id,
            "target_month": req.month,    # MonthlyPlanner reads these from state
            "target_year":  req.year,
        },
    )

    log.info(f"ADK monthly: profile={req.birth_profile_id} month={req.month} year={req.year}")

    # SequentialAgent: planner first, then writer using planner's output_key
    response_text = await _run_and_collect(
        monthly_runner, user_id_str, session_id,
        f"Generate the monthly reading for month={req.month} year={req.year}.",
    )

    ms = int((time.time() - start) * 1000)
    log.info(f"ADK monthly: done in {ms}ms chars={len(response_text)}")

    saved = await _save_reading({
        "birth_profile_id": req.birth_profile_id,
        "session_id": session_id,
        "user_id": req.user_id,
        "reading_type": "monthly",
        "time_frame": f"month_{req.month}_{req.year}",
        "intent": "timing",
        "response": response_text,
        "processing_ms": ms,
    })

    return {
        "reading_id": saved.get("reading_id"),
        "response": response_text,
        "processing_ms": ms,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8004)