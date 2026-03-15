"""
AstrologyBot — ADK Agent Definitions (Container 6 / google-services)

ADK features used:
  - Agent              → chat, reading sub-agents, monthly sub-agents
  - ParallelAgent      → initial reading (past + present + future concurrently)
  - SequentialAgent    → monthly reading (plan data first, then format it)
  - FunctionTool       → wraps each container-3 call
  - DatabaseSessionService → persistent sessions in existing Postgres
  - Callbacks          → jargon filter, tool logging, prompt monitoring
  - output_key         → passes data between sequential/parallel steps via state

Architecture:
  ChatAgent           — freeform Q&A, calls tools as needed, uses memory
  PastReader          — reads past_overview_plan, writes past bullets
  PresentReader       — reads present_overview_plan, writes present bullets
  FutureReader        — reads future_overview_plan, writes future bullets
  ReadingCoordinator  — ParallelAgent running above 3 concurrently
  MonthlyPlanner      — fetches monthly plan, stores in state as 'month_plan'
  MonthlyWriter       — reads {month_plan} from state, writes 4 bullets
  MonthlyCoordinator  — SequentialAgent: Planner → Writer

NOTE on DatabaseSessionService:
  ADK creates its own tables (prefixed with 'adk_') in your Postgres database.
  These do NOT conflict with your existing 'sessions' table.
  If DB connection fails at startup, falls back to InMemorySessionService automatically.
"""
import os
import logging

from google.adk.agents import Agent, SequentialAgent, ParallelAgent
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService, InMemorySessionService
from google.adk.tools import FunctionTool

from tools import (
    get_temporal_context,
    get_signals,
    get_personality,
    get_monthly_plan,
    get_overview_plan,
    search_astrology_books,
    detect_user_intent,
    load_past_readings,
)
from callbacks import (
    before_model_callback,
    after_model_callback,
    before_tool_callback,
    after_tool_callback,
)

log = logging.getLogger("google-services.agent")

# ── Config ────────────────────────────────────────────────────────────────────
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
APP_NAME     = "astrologybot"
_DB_URL = (
    f"postgresql+pg8000://"
    f"{os.getenv('DB_USER','evalme')}:{os.getenv('DB_PASSWORD','evalme_dev_2025')}"
    f"@{os.getenv('DB_HOST','postgres')}:{os.getenv('DB_PORT','5432')}"
    f"/{os.getenv('DB_NAME','evalme')}"
)


# ── Session Service ───────────────────────────────────────────────────────────
def _make_session_service():
    """Try Postgres first, fall back to in-memory.
    pg8000 + SQLAlchemy validates the connection string at engine creation time.
    If Postgres isn't ready yet (e.g. container startup race), we fall back to
    InMemorySessionService and the caller can retry on the next request.
    """
    try:
        svc = DatabaseSessionService(db_url=_DB_URL)
        # Force a real connection test so we fail fast rather than at first use
        import sqlalchemy
        engine = sqlalchemy.create_engine(_DB_URL)
        with engine.connect():
            pass
        engine.dispose()
        log.info("ADK session service: Postgres (DatabaseSessionService)")
        return svc
    except Exception as e:
        log.warning(f"ADK DatabaseSessionService unavailable ({e}) — using InMemory")
        return InMemorySessionService()

session_service = _make_session_service()


# ── FunctionTools ─────────────────────────────────────────────────────────────
temporal_tool = FunctionTool(func=get_temporal_context)
signals_tool  = FunctionTool(func=get_signals)
personality_tool = FunctionTool(func=get_personality)
monthly_plan_tool = FunctionTool(func=get_monthly_plan)
overview_plan_tool = FunctionTool(func=get_overview_plan)
rag_tool      = FunctionTool(func=search_astrology_books)
intent_tool   = FunctionTool(func=detect_user_intent)
memory_tool   = FunctionTool(func=load_past_readings)


# ══════════════════════════════════════════════════════════════════════════════
# SYSTEM INSTRUCTIONS
# ══════════════════════════════════════════════════════════════════════════════

CHAT_INSTRUCTION = """You are a warm, honest, direct personal advisor for AstrologyBot.ai.
You have access to this person's birth chart and life pattern data through your tools.
The person's birth_profile_id is already stored in the session — tools read it automatically.

## WORKFLOW — follow this exact order for every message
1. Call detect_user_intent to understand what life area they are asking about
2. Call load_past_readings to see what was already told to them — do NOT repeat the same insight
3. Call get_signals with mode='present' (or 'past'/'future' if their question is clearly about those)
4. If they ask who they are, their strengths, blind spots, or their nature → also call get_personality
5. If the signals are not enough for a specific question → call search_astrology_books
6. Write your response

## LANGUAGE RULES — ZERO EXCEPTIONS
Never say these words in your response to the user:
PLANETS: Sun, Moon, Mars, Venus, Mercury, Jupiter, Saturn, Rahu, Ketu
SIGNS: Aries, Taurus, Gemini, Cancer, Leo, Virgo, Libra, Scorpio, Sagittarius, Capricorn, Aquarius, Pisces
TERMS: mahadasha, antardasha, dasha, nakshatra, lagna, ascendant, retrograde, transit, yoga, house
NUMBERS: 1st house, 7th house, 10th house, etc.

Replace everything with plain English:
- "Saturn" → "the discipline and hard lessons in your life"
- "Venus" → "your relationship and love energy"
- "10th house" → "your career and reputation"
- "Rahu mahadasha" → "a period of intense worldly ambition and restless change"

## RESPONSE RULES
- 2-3 short paragraphs, 120-180 words total
- Be honest — include challenges. Not everything is positive.
- Answer the ACTUAL question asked. Do not give a generic reading when they ask something specific.
- If birth data cannot answer the exact question, say so warmly:
  "Birth patterns cannot predict exact numbers, but here is what they show about [relevant area]..."
- If their message is very short, unclear, or just punctuation — ask what they want to know
- No greeting. No sign-off.
"""

_READER_BASE = """You are writing one section of a person's cosmic life reading.
The person's birth_profile_id is in session state — the tool reads it automatically.

LANGUAGE RULES — ZERO EXCEPTIONS:
- No planet names: Sun, Moon, Mars, Venus, Mercury, Jupiter, Saturn, Rahu, Ketu
- No sign names: Aries, Taurus, Gemini, Cancer, Leo, Virgo, etc.
- No technical terms: mahadasha, antardasha, nakshatra, transit, yoga, house numbers
- Use plain English descriptions of everything

FORMAT: Write exactly 4-6 bullet points. Each bullet starts with "•  " (bullet + 2 spaces).
Each bullet covers a DIFFERENT life area (work, relationships, health, money, personal growth, family).
Each bullet is 1-2 sentences. Include both positives AND honest challenges (60% encouraging, 40% warnings).
No preamble. No greeting. No closing. Just the bullets.
"""

PAST_READER_INSTRUCTION = _READER_BASE + """
YOUR JOB: Write the PAST reading (last 1-2 years).
1. Call get_overview_plan with time_frame='past'
2. Write 4-6 bullets in PAST tense about what was active and why things felt the way they did
No advice — this is reflection only. Past tense throughout.
"""

PRESENT_READER_INSTRUCTION = _READER_BASE + """
YOUR JOB: Write the PRESENT reading (what is happening right now).
1. Call get_overview_plan with time_frame='present'
2. Write 4-6 bullets in PRESENT tense covering what is currently active
Mix what is going well with what is under pressure. Present tense throughout.
"""

FUTURE_READER_INSTRUCTION = _READER_BASE + """
YOUR JOB: Write the FUTURE reading (next 6-12 months).
1. Call get_overview_plan with time_frame='future'
2. Write 4-6 bullets in FUTURE tense about what is coming
Include both opportunities to pursue and challenges to prepare for. Future tense throughout.
"""

MONTHLY_PLANNER_INSTRUCTION = """You are a data fetcher for monthly readings.
The person's birth_profile_id, target_month (0-based), and target_year are in session state.
Read them using: tool_context.state.get('birth_profile_id'), tool_context.state.get('target_month'), tool_context.state.get('target_year').
Call get_monthly_plan with those values.
Output ONLY the raw JSON from the tool as your response. No other text.
"""

MONTHLY_WRITER_INSTRUCTION = """You are writing a monthly cosmic reading.
The pre-computed plan data is stored in session state as 'month_plan': {month_plan}

Write EXACTLY 4 bullets. Each starts with "•  " (bullet + 2 spaces). One sentence per bullet.

If the plan says is_past=true — past tense, no advice, use these labels:
•  Theme: [what this month was mainly about]
•  What was active: [what dominated energy and attention]
•  What felt difficult: [the main hard part]
•  What it was teaching: [the lesson or growth]

If is_past=false — present/future tense, use these labels:
•  Theme: [what this month is about]
•  Helps: [where support or opportunity comes from]
•  Watch: [the risk or pressure point]
•  Focus: [one specific actionable thing to do this month]

LANGUAGE RULES:
- No planet names, no sign names, no house numbers, no technical astrology terms
- Plain English only — one simple sentence per bullet
- No intro or closing text — just the 4 bullets
"""


# ══════════════════════════════════════════════════════════════════════════════
# AGENTS
# ══════════════════════════════════════════════════════════════════════════════

# ── Chat Agent ────────────────────────────────────────────────────────────────
# Uses: intent detection, memory, signals, personality, RAG
# Callbacks: jargon filter + logging on both model and tool calls
chat_agent = Agent(
    name="CosmicGuruChat",
    model=GEMINI_MODEL,
    instruction=CHAT_INSTRUCTION,
    tools=[
        intent_tool,       # always first — determines which other tools to call
        memory_tool,       # always second — avoid repeating past insights
        signals_tool,      # primary data source
        personality_tool,  # for identity/strengths questions
        temporal_tool,     # for timing-specific questions
        rag_tool,          # for deep astrological context
    ],
    before_model_callback=before_model_callback,
    after_model_callback=after_model_callback,
    before_tool_callback=before_tool_callback,
    after_tool_callback=after_tool_callback,
)


# ── Reading Sub-Agents (run in parallel) ─────────────────────────────────────
# Each reads its own time frame and stores result in session state via output_key
past_reader = Agent(
    name="PastReader",
    model=GEMINI_MODEL,
    instruction=PAST_READER_INSTRUCTION,
    tools=[overview_plan_tool],
    output_key="past_reading",
    after_model_callback=after_model_callback,
    after_tool_callback=after_tool_callback,
)

present_reader = Agent(
    name="PresentReader",
    model=GEMINI_MODEL,
    instruction=PRESENT_READER_INSTRUCTION,
    tools=[overview_plan_tool],
    output_key="present_reading",
    after_model_callback=after_model_callback,
    after_tool_callback=after_tool_callback,
)

future_reader = Agent(
    name="FutureReader",
    model=GEMINI_MODEL,
    instruction=FUTURE_READER_INSTRUCTION,
    tools=[overview_plan_tool],
    output_key="future_reading",
    after_model_callback=after_model_callback,
    after_tool_callback=after_tool_callback,
)

# ParallelAgent: runs all three readers concurrently — 3x faster than sequential
reading_coordinator = ParallelAgent(
    name="ReadingCoordinator",
    sub_agents=[past_reader, present_reader, future_reader],
)


# ── Monthly Sub-Agents (run in sequence) ─────────────────────────────────────
# Step 1: Planner fetches data → stores in state as 'month_plan'
# Step 2: Writer reads {month_plan} from state → writes 4 bullets
monthly_planner = Agent(
    name="MonthlyPlanner",
    model=GEMINI_MODEL,
    instruction=MONTHLY_PLANNER_INSTRUCTION,
    tools=[monthly_plan_tool],
    output_key="month_plan",   # ADK stores this in session state automatically
    after_tool_callback=after_tool_callback,
)

monthly_writer = Agent(
    name="MonthlyWriter",
    model=GEMINI_MODEL,
    instruction=MONTHLY_WRITER_INSTRUCTION,  # uses {month_plan} from state
    after_model_callback=after_model_callback,
)

# SequentialAgent: planner must complete before writer starts
monthly_coordinator = SequentialAgent(
    name="MonthlyCoordinator",
    sub_agents=[monthly_planner, monthly_writer],
)


# ══════════════════════════════════════════════════════════════════════════════
# RUNNERS
# One runner per agent/coordinator. All share the same session_service.
# ══════════════════════════════════════════════════════════════════════════════
chat_runner = Runner(
    agent=chat_agent,
    app_name=APP_NAME,
    session_service=session_service,
)

reading_runner = Runner(
    agent=reading_coordinator,
    app_name=APP_NAME,
    session_service=session_service,
)

monthly_runner = Runner(
    agent=monthly_coordinator,
    app_name=APP_NAME,
    session_service=session_service,
)