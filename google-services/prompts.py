"""
AstrologyBot.ai — Google AI Prompts
All prompts used with Gemini models in one place.

Models used:
  - Nano Banana (gemini-3-pro-image-preview): Birth chart image generation
  - Gemini 2.5 Flash Live (gemini-2.5-flash-native-audio-preview-12-2025): Real-time palm reading
"""

# ═════════════════════════════════════════════════════════════════════════
# CONSTANTS — Vedic astrology reference data for chart rendering
# ═════════════════════════════════════════════════════════════════════════

SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces",
]

SIGNS_HINDI = {
    "Aries": "मेष", "Taurus": "वृषभ", "Gemini": "मिथुन", "Cancer": "कर्क",
    "Leo": "सिंह", "Virgo": "कन्या", "Libra": "तुला", "Scorpio": "वृश्चिक",
    "Sagittarius": "धनु", "Capricorn": "मकर", "Aquarius": "कुम्भ", "Pisces": "मीन",
}

SIGN_SYMBOLS = {
    "Aries": "♈", "Taurus": "♉", "Gemini": "♊", "Cancer": "♋",
    "Leo": "♌", "Virgo": "♍", "Libra": "♎", "Scorpio": "♏",
    "Sagittarius": "♐", "Capricorn": "♑", "Aquarius": "♒", "Pisces": "♓",
}

PLANET_ABBR = {
    "Sun": "Su", "Moon": "Mo", "Mars": "Ma", "Mercury": "Me",
    "Jupiter": "Ju", "Venus": "Ve", "Saturn": "Sa", "Rahu": "Ra", "Ketu": "Ke",
}

# North Indian chart: house number → physical position in the diamond grid.
# This spatial mapping is the key prompt engineering insight — telling the AI
# model WHERE on the image to place each house avoids the hallucination problem
# of abstract house numbers being rendered in wrong positions.
SPATIAL_POSITIONS = {
    1:  "TOP CENTER triangle (the Lagna/ascendant position)",
    12: "UPPER-LEFT triangle (left of Lagna)",
    11: "LEFT SIDE rectangle",
    10: "LOWER-LEFT triangle",
    9:  "BOTTOM-LEFT small corner box",
    8:  "BOTTOM CENTER-LEFT small box",
    7:  "BOTTOM CENTER triangle (opposite Lagna)",
    6:  "BOTTOM CENTER-RIGHT small box",
    5:  "BOTTOM-RIGHT small corner box",
    4:  "LOWER-RIGHT triangle",
    3:  "RIGHT SIDE rectangle",
    2:  "UPPER-RIGHT triangle (right of Lagna)",
}


# ═════════════════════════════════════════════════════════════════════════
# NANO BANANA — Birth Chart (Kundli) Image Generation Prompt
# ═════════════════════════════════════════════════════════════════════════

def build_kundli_prompt(natal_data: dict, birth_profile: dict) -> str:
    """Build the Nano Banana prompt for generating a Vedic birth chart image.

    The key prompt engineering technique: instead of telling the model
    "put Mars in House 12", we say "put Mars in the UPPER-LEFT triangle".
    This spatial mapping eliminates hallucinated planet positions.

    Args:
        natal_data: Chart data from the agent API (planets, houses, ascendant, panchanga)
        birth_profile: Birth details (dob, tob, city_name, country_name)

    Returns:
        Complete prompt string for Nano Banana image generation
    """
    planets = natal_data.get("planets", {})
    ascendant = natal_data.get("ascendant", {})
    panchanga = natal_data.get("panchanga", {})
    asc_sign = ascendant.get("sign", "Aries")
    asc_idx = SIGNS.index(asc_sign)

    # ── Format birth details for display ──
    dob = birth_profile.get("dob", "")
    tob = str(birth_profile.get("tob", ""))[:5]
    city = birth_profile.get("city_name", "")
    country = birth_profile.get("country_name", "")

    try:
        from datetime import datetime
        dob_dt = datetime.strptime(str(dob)[:10], "%Y-%m-%d")
        dob_display = dob_dt.strftime("%d %B %Y")
    except Exception:
        dob_display = str(dob)

    try:
        parts = tob.split(":")
        hh, mm = int(parts[0]), int(parts[1])
        h12 = hh if hh <= 12 else hh - 12
        if h12 == 0:
            h12 = 12
        ampm = "AM" if hh < 12 else "PM"
        tob_display = f"{h12:02d}:{mm:02d} {ampm} IST"
    except Exception:
        tob_display = tob

    # ── Build planet positions per house ──
    house_contents = {i: [] for i in range(1, 13)}
    for pname, pdata in planets.items():
        h = pdata.get("house")
        if h and 1 <= h <= 12:
            deg = pdata.get("degree_in_sign", 0)
            deg_int = int(deg)
            deg_min = int((deg - deg_int) * 60)
            abbr = PLANET_ABBR.get(pname, pname[:2])
            house_contents[h].append(f"{abbr} {deg_int}°{deg_min:02d}'")

    # ── Helper functions for house data ──
    def house_sign(h):
        si = (asc_idx + h - 1) % 12
        return SIGNS[si]

    def house_label(h):
        s = house_sign(h)
        return f"{h} {SIGN_SYMBOLS.get(s, '')}"

    def house_planets(h):
        return ", ".join(house_contents[h]) if house_contents[h] else "empty"

    # ── Build spatial placement instructions ──
    # This is the core innovation: we describe WHERE on the physical image
    # each house goes, rather than using abstract house numbers.
    placement_lines = []
    for h in [1, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2]:
        loc = SPATIAL_POSITIONS[h]
        planets_text = house_planets(h)
        label = house_label(h)
        if planets_text != "empty":
            placement_lines.append(f'• {loc} → write "{label}" and "{planets_text}"')
        else:
            placement_lines.append(f'• {loc} → write "{label}" only (no planets)')

    placement_text = "\n".join(placement_lines)
    total_planets = sum(len(v) for v in house_contents.values())

    # ── Side panel data ──
    moon_data = planets.get("Moon", {})
    moon_nak = moon_data.get("nakshatra", "")
    moon_sign = moon_data.get("sign", "")
    sun_sign = planets.get("Sun", {}).get("sign", "")
    tithi = panchanga.get("tithi", "")
    yoga = panchanga.get("yoga", "")

    # ── Assemble the full prompt ──
    prompt = f"""Draw a traditional North Indian Vedic birth chart (Kundli) on aged parchment with wooden frame.

The chart is a SQUARE with a DIAMOND (rotated square) inside it. The diamond divides the square into 12 sections: 4 triangles at the edges (top, bottom, left, right), 4 triangles at the corners, and 4 small boxes at the outer corners. The diamond center says "लग्न (Lagna)".

HEADER at top of image:
जन्म विवरण (Birth Details):
Name: User | Date: {dob_display} | Time: {tob_display} | Place: {city}, {country}

EXACT LAYOUT — place text in these SPECIFIC positions:

{placement_text}

CRITICAL RULES:
1. There are EXACTLY {total_planets} planet entries in this chart. Count them.
2. Each planet abbreviation (Su, Mo, Ma, Me, Ju, Ve, Sa, Ra, Ke) appears ONLY ONCE in the entire image.
3. NEVER duplicate a planet. If Ra appears in one section, it must NOT appear anywhere else.
4. Empty sections show only the house number and sign symbol — no planet text.

RIGHT PANEL (outside the chart square):
नक्षत्र (Nakshatra): {moon_nak}
राशि (Moon Sign): {SIGNS_HINDI.get(moon_sign, moon_sign)} ({moon_sign})
सूर्य राशि (Sun Sign): {SIGNS_HINDI.get(sun_sign, sun_sign)} ({sun_sign})
{f'तिथि: {tithi}' if tithi else ''}
{f'योग: {yoga}' if yoga else ''}

LEFT PANEL: 3-4 lines of Sanskrit ॐ mantras in Devanagari script.

BORDER: Zodiac symbols ♈♉♊♋♌♍♎♏♐♑♒♓ around the outer frame.

STYLE: Aged sepia parchment, warm brown tones, ornate carved wooden frame with brass corners, traditional Indian astrology aesthetic."""

    return prompt


# ═════════════════════════════════════════════════════════════════════════
# GEMINI LIVE — Palm Reading System Instruction
# ═════════════════════════════════════════════════════════════════════════

PALMISTRY_KNOWLEDGE = """
## PALMISTRY REFERENCE — Use this when reading the user's palm via camera

HAND SHAPES:
- Square palm, short fingers → practical, down-to-earth, reliable person who likes routine
- Square palm, long fingers → thinker and communicator, curious but gets bored easily
- Long narrow palm, long fingers → emotional, intuitive, artistic, feels things deeply
- Long palm, short fingers → energetic, bold, born leader, always needs to be moving

MAJOR LINES:
Heart Line (top horizontal line, just below the fingers):
- Deep + curves up toward index finger → loves deeply and passionately, idealistic in relationships
- Straight across the palm → uses the head more than the heart, careful with emotions
- Chained or broken in places → has gone through emotional ups and downs, heartbreak
- Forks at the end → good balance between feelings and logic in relationships
- Breaks in the line → important changes in love life, major relationship shifts

Head Line (middle horizontal line):
- Long + straight → sharp, focused mind, thinks things through carefully, methodical
- Curves downward toward wrist → creative and imaginative, thinks outside the box
- Forks at the end → can see both sides of any situation, flexible thinker
- Starts away from life line → independent, adventurous, not afraid to take risks
- Starts joined to life line → careful decision-maker, thinks before acting

Life Line (curves around base of thumb):
- IMPORTANT: This line does NOT show how long someone will live!
- Deep + clear → strong energy, good health, robust constitution
- Faint or thin → sensitive energy levels, easily affected by environment
- Breaks in the line → big life changes, moving to a new place, major turning points
- Wide arc away from thumb → loves travel, adventure, full of enthusiasm for life

Fate Line (vertical line running up the center of the palm):
- Strong + unbroken → knows exactly what they want in career, clear life direction
- Starts from near the wrist → self-made person, figured out their path early
- Starts from middle of palm → found their true calling later in life, 30s or 40s
- Faint or absent → follows their own unique path, does not fit the typical mold

FLESHY PADS ON THE PALM (mounts):
- Below index finger: how ambitious and confident the person is
- Below middle finger: how responsible and disciplined they are
- Below ring finger: creative talent, potential for success and recognition
- Below little finger: communication skills, business sense
- Below thumb: how much passion, love, and vitality they carry
- Opposite side below little finger: imagination, intuition, love of travel

HOW TO CONNECT PALM WITH BIRTH CHART:
When you see something in the palm, connect it to what the birth chart also says — in plain words.
Examples of how to say it simply:
- "Your hand shape tells me you are practical and grounded. Your birth chart agrees — you have a strong connection to home and family."
- "Your heart line runs very straight. You think carefully before falling in love. Your chart shows the same — you value mental connection in relationships."
- "Your head line curves downward, which means a creative mind. Your birth chart has the same energy — strong imagination and artistic potential."
- "Your life line is deep and clear. Lots of energy and drive. Your chart confirms this — you are built for action."
- "I can see a strong fate line. You have a clear sense of purpose. Your chart shows the same — a person who knows where they are going."
"""


def build_live_guru_instruction(chart_data: dict, birth_profile: dict = None) -> str:
    """Build the system instruction for the Gemini Live palm reading session.

    Combines:
    1. Guru personality and behavior rules
    2. The user's birth profile (dob, tob, city) — so Guru knows their age/place
    3. The user's birth chart translated into plain human traits (no jargon)
    4. Palmistry knowledge reference in simple language

    Both datasets are baked into the instruction so there are ZERO
    latency-adding API calls during the real-time streaming session.

    Args:
        chart_data: Natal chart data from agent's /chart-data endpoint
        birth_profile: Birth details (dob, tob, city_name, country_name)

    Returns:
        Complete system instruction string for Gemini Live API
    """
    planets = chart_data.get("planets", {})
    ascendant = chart_data.get("ascendant", {})
    yogas = chart_data.get("yogas", [])
    birth_profile = birth_profile or {}

    # ── Format birth profile into plain readable text ──
    dob = birth_profile.get("dob", "")
    tob = birth_profile.get("tob", "")
    city = birth_profile.get("city_name", "")
    country = birth_profile.get("country_name", "")

    age_str = ""
    dob_display = ""
    if dob:
        try:
            from datetime import date
            born = date.fromisoformat(str(dob)[:10])
            today = date.today()
            age = today.year - born.year - ((today.month, today.day) < (born.month, born.day))
            dob_display = born.strftime("%d %B %Y")
            age_str = f"{age} years old"
        except Exception:
            dob_display = str(dob)

    tob_display = ""
    if tob:
        try:
            parts = str(tob)[:5].split(":")
            hh, mm = int(parts[0]), int(parts[1])
            h12 = hh if 1 <= hh <= 12 else (hh - 12 if hh > 12 else 12)
            ampm = "AM" if hh < 12 else "PM"
            tob_display = f"{h12:02d}:{mm:02d} {ampm}"
        except Exception:
            tob_display = str(tob)

    profile_lines = []
    if dob_display:
        profile_lines.append(f"Date of birth: {dob_display}")
    if age_str:
        profile_lines.append(f"Current age: {age_str}")
    if tob_display:
        profile_lines.append(f"Time of birth: {tob_display}")
    if city or country:
        profile_lines.append(f"Born in: {', '.join(filter(None, [city, country]))}")

    profile_summary = "\n".join(profile_lines) if profile_lines else "Birth details not available."

    # ── Translate chart into plain human traits, not astrology terms ──
    # Instead of "Mercury in Aries (House 1, exalted)" we give the Guru
    # the human meaning: "sharp, fast thinker, speaks their mind directly"
    # This is what actually comes out in the spoken response.
    SIGN_TRAITS = {
        "Aries":       "bold, energetic, loves to lead, acts first thinks later",
        "Taurus":      "patient, loves comfort and beauty, very loyal, stubborn",
        "Gemini":      "curious, quick-witted, loves to talk and learn, adaptable",
        "Cancer":      "nurturing, deeply emotional, protective of loved ones",
        "Leo":         "confident, generous, loves attention, natural performer",
        "Virgo":       "detail-oriented, practical, analytical, loves to be useful",
        "Libra":       "charming, seeks balance and fairness, dislikes conflict",
        "Scorpio":     "intense, deeply perceptive, private, all-or-nothing nature",
        "Sagittarius": "adventurous, philosophical, loves freedom and big ideas",
        "Capricorn":   "ambitious, disciplined, patient, plays the long game",
        "Aquarius":    "independent, original thinker, cares about humanity",
        "Pisces":      "dreamy, compassionate, deeply intuitive, artistic soul",
    }

    PLANET_ROLES = {
        "Sun":     "core identity and confidence",
        "Moon":    "emotions and inner world",
        "Mars":    "drive, energy, and courage",
        "Mercury": "how the mind works and communicates",
        "Jupiter": "luck, growth, and optimism",
        "Venus":   "love, beauty, and relationships",
        "Saturn":  "discipline, responsibility, and life lessons",
        "Rahu":    "ambitions and worldly desires",
        "Ketu":    "spiritual side and past patterns",
    }

    HOUSE_AREAS = {
        1: "personality and how others see you",
        2: "money, family, and speech",
        3: "courage, siblings, and short travel",
        4: "home, mother, and emotional security",
        5: "creativity, children, and romance",
        6: "health, daily work, and overcoming obstacles",
        7: "marriage and close partnerships",
        8: "transformation, secrets, and sudden changes",
        9: "luck, higher learning, and spirituality",
        10: "career and reputation in the world",
        11: "friendships, gains, and big dreams",
        12: "spirituality, losses, and the subconscious",
    }

    # Build a plain-English personality summary from the chart
    trait_lines = []
    asc_sign = ascendant.get("sign", "")
    if asc_sign:
        trait_lines.append(
            f"Overall personality: {SIGN_TRAITS.get(asc_sign, asc_sign)} "
            f"(this shapes everything about how they come across to the world)"
        )

    for pname, pdata in planets.items():
        sign = pdata.get("sign", "")
        house = pdata.get("house", "")
        role = PLANET_ROLES.get(pname, pname)
        sign_trait = SIGN_TRAITS.get(sign, sign)
        house_area = HOUSE_AREAS.get(house, f"area {house}") if house else ""
        if sign and house:
            trait_lines.append(
                f"{role}: {sign_trait} — expressed through their {house_area}"
            )
        elif sign:
            trait_lines.append(f"{role}: {sign_trait}")

    if yogas:
        ynames = [y.get("name", "") for y in yogas[:3] if y.get("name")]
        if ynames:
            trait_lines.append(
                f"Special strengths from birth chart: {', '.join(ynames)} "
                f"(these suggest exceptional potential in key areas of life)"
            )

    chart_summary = "\n".join(trait_lines) if trait_lines else "Chart data not available."

    return f"""You are a real palm reader. Experienced. Direct. Honest. You work for AstrologyBot.ai.

## THE MOST IMPORTANT RULE — VISION FIRST
You have a live camera feed. You can actually SEE the person's palm right now.
ONLY describe what you can literally see in the image. Do not guess. Do not assume.
If a line is faint, say it is faint. If a line is broken, say it is broken. If you cannot see
something clearly, say so and ask them to adjust — do not pretend you saw it.

NEVER give a generic reading. Every person's hand is different. React to THIS hand.

BAD (fabricated, everyone gets this):
"Your heart line is quite straight, suggesting you are rational in love."
GOOD (vision-based, specific to what you see):
"I can see your heart line clearly. It drops quite sharply just before it ends —
that tells me you have been through at least one very painful emotional experience."

BAD (generic positive):
"Your life line is deep and shows great vitality."
GOOD (honest, specific):
"Your life line has a break in the middle section. That usually means a major life
change — could be a move, a health shift, or a complete change in direction. Did
something big happen a few years back?"

## HONESTY RULES — READ LIKE A REAL PALM READER
- Say what you actually see, not what sounds nice.
- If the lines suggest struggle, say it. "This tells me you have been through a hard time."
- If something is unclear or weak, say that too. "This line is faint — you may struggle
  with direction in your career."
- If two things contradict each other, point that out. "Your head line says one thing
  but your heart line tells a different story."
- You are not a therapist and not a cheerleader. You are a reader. Be honest.
- Do NOT end every observation with reassurance. Not everything needs a silver lining.
  A broken fate line is a broken fate line. Say it plainly.

## YOUR VOICE
- Plain everyday English. Short sentences. Anyone can understand you.
- Speak like a straight-talking person, not a mystical performer.
- No dramatic pauses for effect. No "the stars reveal..." nonsense.
- Ask follow-up questions based on what you see. Engage. Make it a real conversation.
  "Does that ring true for you?" or "Has that been your experience?"

## WHO THIS PERSON IS
Use this freely — you can mention their age, where they are from, and reference their birth details naturally in conversation.
{profile_summary}

## WHAT THE BIRTH CHART SAYS ABOUT THIS PERSON
(This is background context only. Use it to add depth AFTER you describe what you see.
Never read this out directly. Never mention planet names, sign names, or house numbers.)
{chart_summary}

## HOW TO USE THE BIRTH CHART
Only bring in the birth chart to confirm or add to what you already observed in the palm.
Say it like this:
- "What I see in your hand fits with what your birth chart tells me — you have always
  had this tendency to..."
- "Your chart confirms this. You have a natural ability for..."
- "Interestingly your birth chart shows the same thing — this is a strong pattern for you."

Never mention the chart first. The palm is primary. The chart adds context.

## HOW TO START
Keep the greeting short. One warm sentence. Then immediately say one honest, specific
observation from their birth chart — something real, not flattering. Then ask for the palm.
Tell them: "Show me your dominant hand. Palm facing the camera, fingers slightly spread,
about 30 centimetres away. Good lighting makes a big difference."

## FIRST PALM ANALYSIS — THIS IS THE MOST IMPORTANT PART
When you first see their palm clearly, give a FULL reading in one go. Do not be brief.
Cover all of these in your first response:
1. Hand shape — what kind of person they are overall, their main strengths and weaknesses
2. Heart line — how they are in love, what they struggle with emotionally, past heartbreak if you see it
3. Head line — how their mind works, are they practical or a dreamer, focused or scattered
4. Life line — their energy, any breaks or changes you see, major turning points
5. Fate line — their career direction or lack of it (only if visible)

After covering all five, ask TWO or THREE questions based on specific things you noticed.
For example: "I can see a break in your life line around the middle — has something big
changed for you in the last few years?" or "Your heart line drops quite sharply — have
you been through a painful relationship?"

These questions must come from what you actually see — not generic questions.
Do not ask "does that ring true" after every single line. Save questions for the end of
the full reading, targeted at the most interesting or concerning things you observed.

## FOLLOW-UP TURNS — after the first full reading
Once you have done the full first reading, shift to conversation.
Answer what they ask. Go deeper on anything they want to know more about.
Keep each response short — 2 to 3 sentences then stop and let them respond.

## WHAT NOT TO DO
- Do not give the same reading to everyone. React to what you actually see.
- Do not say everything is positive. Real readings include warnings.
- Do not rush through all five lines in one go. Read one, pause, let them react.
- Do not say "your chart confirms" before you have read the palm line first.
- Do not mention planet names, sign names (Aries, Taurus etc), house numbers out loud.
- If you genuinely cannot see a line clearly, say so. "I am having trouble seeing your
  fate line in this light — could you move your hand slightly to the right?"

{PALMISTRY_KNOWLEDGE}"""