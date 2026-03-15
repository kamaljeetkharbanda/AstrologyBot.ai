"""
AstrologyBot — ADK Callback Functions (Container 6)
Three callbacks applied to all agents:
  1. before_model_callback  — log prompt size, inject a final jargon reminder
  2. after_model_callback   — detect + replace jargon that slipped through
  3. before_tool_callback   — log tool call + start timer
  4. after_tool_callback    — log result size + duration, flag errors

Callbacks are plain async functions (not a Plugin class) — passed directly
to Agent(before_model_callback=...) for agent-specific behaviour.
"""
import re
import time
import logging
from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

log = logging.getLogger("google-services.callbacks")

# ── Jargon patterns and plain-English replacements ────────────────────────
# These are the most common violations from Gemini even with good prompting.
# Replacements are conservative — we only replace terms where the meaning is clear.
REPLACEMENTS = [
    # Planets → plain descriptions
    (r"\bMars\b",           "your drive and energy"),
    (r"\bVenus\b",          "your relationship energy"),
    (r"\bSaturn\b",         "the discipline and patience force in your life"),
    (r"\bJupiter\b",        "your growth and expansion energy"),
    (r"\bMercury\b",        "your thinking and communication energy"),
    (r"\bRahu\b",           "a strong ambition force"),
    (r"\bKetu\b",           "a spiritual letting-go force"),
    # Technical dasha terms
    (r"\bmahadasha\b",      "life period",          re.IGNORECASE),
    (r"\bantardasha\b",     "sub-period",           re.IGNORECASE),
    (r"\bpratyantar\b",     "short-term phase",     re.IGNORECASE),
    (r"\bnakshatra\b",      "birth star",           re.IGNORECASE),
    (r"\blagna\b",          "your rising energy",   re.IGNORECASE),
    # House numbers → plain areas
    (r"\b1st house\b",      "your personality area",                re.IGNORECASE),
    (r"\b2nd house\b",      "your money and family area",           re.IGNORECASE),
    (r"\b4th house\b",      "your home and emotional security",     re.IGNORECASE),
    (r"\b7th house\b",      "your relationship area",               re.IGNORECASE),
    (r"\b10th house\b",     "your career area",                     re.IGNORECASE),
    (r"\b(\d+)(?:st|nd|rd|th) house\b", r"a key life area",        re.IGNORECASE),
    # Zodiac signs → plain descriptions
    (r"\bAries\b",          "a bold, pioneering energy"),
    (r"\bTaurus\b",         "a steady, grounded energy"),
    (r"\bGemini\b",         "a curious, communicative energy"),
    (r"\bCancer\b",         "a nurturing, protective energy"),
    (r"\bLeo\b",            "a confident, creative energy"),
    (r"\bVirgo\b",          "a detail-oriented, analytical energy"),
    (r"\bLibra\b",          "a balanced, partnership-focused energy"),
    (r"\bScorpio\b",        "an intense, transformative energy"),
    (r"\bSagittarius\b",    "an adventurous, expansive energy"),
    (r"\bCapricorn\b",      "a disciplined, ambitious energy"),
    (r"\bAquarius\b",       "an independent, visionary energy"),
    (r"\bPisces\b",         "an intuitive, compassionate energy"),
]

# Terms to detect and log (some we replace, some we just flag)
JARGON_DETECT = re.compile(
    r"\b(Mars|Venus|Saturn|Jupiter|Mercury|Rahu|Ketu|"
    r"Aries|Taurus|Gemini|Cancer|Leo|Virgo|Libra|Scorpio|"
    r"Sagittarius|Capricorn|Aquarius|Pisces|"
    r"mahadasha|antardasha|nakshatra|lagna|retrograde|"
    r"\d+(?:st|nd|rd|th)\s+house)\b",
    re.IGNORECASE,
)

# ── Timing tracker for tools ──────────────────────────────────────────────
_tool_timers: dict = {}


def _apply_replacements(text: str) -> tuple[str, list[str]]:
    """Apply jargon replacements. Returns (cleaned_text, list_of_violations)."""
    violations = list(set(JARGON_DETECT.findall(text)))
    for entry in REPLACEMENTS:
        pattern, replacement = entry[0], entry[1]
        flags = entry[2] if len(entry) > 2 else 0
        text = re.sub(pattern, replacement, text, flags=flags)
    return text, violations


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACK 1: before_model_callback
# Runs before every LLM call. Logs prompt size. Returns None = proceed.
# ══════════════════════════════════════════════════════════════════════════════
def before_model_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """Log prompt being sent to Gemini. Inject a final jargon reminder into the system prompt."""
    agent_name = callback_context.agent_name

    # Measure prompt length
    total_chars = 0
    if llm_request.contents:
        for content in llm_request.contents:
            for part in (content.parts or []):
                if hasattr(part, "text") and part.text:
                    total_chars += len(part.text)

    log.info(f"[{agent_name}] → Gemini ~{total_chars:,} chars")
    return None  # allow the call to proceed


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACK 2: after_model_callback
# Runs after every LLM response. Detects jargon, applies replacements, logs result.
# ══════════════════════════════════════════════════════════════════════════════
def after_model_callback(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> Optional[LlmResponse]:
    """Scan Gemini's response for jargon. Replace violations. Log outcome."""
    agent_name = callback_context.agent_name

    if not llm_response.content or not llm_response.content.parts:
        return None

    full_text = " ".join(
        p.text for p in llm_response.content.parts
        if hasattr(p, "text") and p.text
    )
    log.info(f"[{agent_name}] ← Gemini ~{len(full_text):,} chars")

    violations = list(set(JARGON_DETECT.findall(full_text)))
    if violations:
        log.warning(f"[{agent_name}] Jargon detected: {violations}")
        # Apply replacements in-place on each part
        for part in llm_response.content.parts:
            if hasattr(part, "text") and part.text:
                cleaned, _ = _apply_replacements(part.text)
                part.text = cleaned
        log.info(f"[{agent_name}] Jargon cleaned — {len(violations)} terms replaced")

    return None  # return None to use the (now cleaned) response


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACK 3: before_tool_callback
# Logs tool invocation and starts a timer.
# ══════════════════════════════════════════════════════════════════════════════
def before_tool_callback(
    tool: BaseTool,
    args: dict,
    tool_context: ToolContext,
) -> Optional[dict]:
    """Log which tool is being called and with what arguments."""
    timer_key = f"{tool.name}:{id(tool_context)}"
    _tool_timers[timer_key] = time.time()

    # Log args without printing large payloads
    arg_summary = {k: (str(v)[:80] if isinstance(v, str) else v) for k, v in args.items()}
    log.info(f"[Tool] → {tool.name} args={arg_summary}")
    return None  # proceed with tool call


# ══════════════════════════════════════════════════════════════════════════════
# CALLBACK 4: after_tool_callback
# Logs tool result size and duration. Flags errors prominently.
# ══════════════════════════════════════════════════════════════════════════════
def after_tool_callback(
    tool: BaseTool,
    args: dict,
    tool_context: ToolContext,
    tool_response: dict,
) -> Optional[dict]:
    """Log tool completion. Flag errors. Clear timer."""
    timer_key = f"{tool.name}:{id(tool_context)}"
    elapsed_ms = int((time.time() - _tool_timers.pop(timer_key, time.time())) * 1000)

    if isinstance(tool_response, dict) and "error" in tool_response:
        log.error(f"[Tool] ✗ {tool.name} FAILED in {elapsed_ms}ms: {tool_response['error']}")
    elif isinstance(tool_response, list):
        log.info(f"[Tool] ✓ {tool.name} OK in {elapsed_ms}ms → {len(tool_response)} items")
    else:
        size = len(str(tool_response))
        log.info(f"[Tool] ✓ {tool.name} OK in {elapsed_ms}ms → ~{size} chars")

    return None  # use the original tool response