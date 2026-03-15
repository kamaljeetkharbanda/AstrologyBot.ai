# 🔮 AstrologyBot.ai — Gemini Live Agent Challenge

**The first AI that reads your palm AND your birth chart together — live.**

> **Category:** Live Agent 🗣️  
> **Live Website:** [https://astrologybot.ai](https://astrologybot.ai)  
> **Demo Video:** [Watch on YouTube](https://www.youtube.com/watch?v=mOqKtALjEn0)  


#GeminiLiveAgentChallenge

---

## 📃 Project Summary

AstrologyBot is a real-time, multimodal AI astrologer that combines **two ancient divination systems** — palm reading and Vedic birth chart analysis — in a single live voice conversation.

Users enter their birth details, and the system:
1. **Generates an AI birth chart image** using Nano Banana (Gemini image generation) with astronomically precise planet positions calculated via Swiss Ephemeris
2. **Starts a live palm reading session** where the user shows their palm to the camera while speaking naturally with the AI Guru
3. **Cross-references palm lines with the birth chart** in real-time, giving insights that combine both systems
4. **Answers life questions** via an ADK multi-agent system that queries a RAG knowledge base of astrology books

### What makes it unique
- **Multimodal input:** Simultaneous audio (voice) + video (palm camera) + text (birth data)
- **Multimodal output:** Real-time voice responses + AI-generated chart images + text transcripts
- **Natural interruption:** User can interrupt the Guru mid-sentence — browser AEC handles echo cancellation
- **Zero-latency context:** Birth chart data is pre-fetched and baked into the Gemini Live system instruction before the session starts — no API calls during streaming

### Technologies Used
- **Gemini Live API** (`gemini-2.5-flash-native-audio-preview-12-2025`) — Real-time bidirectional audio + video streaming
- **Gemini Image Generation** (`gemini-3-pro-image-preview` / Nano Banana) — AI-generated Vedic Kundli birth chart images
- **Gemini Flash** (`gemini-3.1-pro-preview`) — ADK agent reasoning for chat, readings, and monthly analysis
- **Google GenAI SDK** (`google-genai`) — All Gemini API interactions
- **Google ADK** (`google-adk`) — Multi-agent orchestration with ParallelAgent, SequentialAgent, FunctionTools, and Callbacks
- **Google Cloud Run** — Serverless deployment of google-services container
- **Google Compute Engine** — VM hosting for database, agent, gateway, and frontend
- **FastAPI** — WebSocket proxy + REST API endpoints
- **PostgreSQL + pgvector** — Vector search for RAG over astrology books
- **Apache AGE** — Graph database for astrological knowledge relationships
- **React** — Frontend with AudioWorklet-based mic capture and playback

### Findings & Learnings
- **Spatial prompt engineering** for Kundli image generation: Using physical position descriptions ("LOWER-RIGHT triangle") instead of abstract house numbers achieves 100% accurate planet placement — Gemini hallucinates positions with abstract references
- **Browser AEC is free:** The Web Audio API's built-in Acoustic Echo Cancellation handles echo perfectly — no half-duplex mic gating needed. This was the biggest debugging breakthrough
- **AudioWorklet `process()` signature matters:** `process(inputs, outputs)` not `process(outputs)` — the wrong signature silently fails because `outputs` binds to the `inputs` parameter
- **Pre-baking context beats real-time tool calls:** For live streaming, fetching all data before `client.aio.live.connect()` and embedding it in the system instruction eliminates latency entirely

---

## 👨‍💻 Public Code Repository

This repository contains the **google-services** container — the core of the Gemini integration — plus the audio worklet files used by the frontend.

### Repository Structure

```
├── google-services/
│   ├── main.py           # FastAPI: Gemini Live WebSocket, Nano Banana image gen, ADK chat/reading/monthly
│   ├── agent.py          # ADK agents: ChatAgent, ParallelAgent (readings), SequentialAgent (monthly)
│   ├── prompts.py        # All Gemini prompts: spatial Kundli prompt, palm reading guru, ADK instructions
│   ├── tools.py          # ADK FunctionTools: wraps agent API calls for Gemini reasoning
│   ├── callbacks.py      # ADK callbacks: jargon detection/replacement, logging, metrics
│   ├── Dockerfile        # Container build
│   └── requirements.txt  # Python dependencies
├── audio-worklets/
│   ├── pcm-processor.js      # Mic capture: 48kHz→16kHz downsampling, Float32→Int16 PCM
│   └── playback-worklet.js   # Guru voice: queued Int16→Float32 playback at 24kHz (continuous stream)
├── docker-compose.yml    # Run google-services locally
├── .env.example          # Environment variables template
└── README.md             # This file
```

### Spin-up Instructions

```bash
# 1. Clone
git clone https://github.com/YOUR_USER/astrologybot-google-services.git
cd astrologybot-google-services

# 2. Configure
cp .env.example .env
# Edit .env: add your GOOGLE_API_KEY (from https://aistudio.google.com/apikey)
# Set AGENT_URL to the hosted backend

# 3. Run
docker compose up -d

# 4. Verify
curl http://localhost:8004/health
# Should return: {"status":"healthy","image_model":"gemini-3-pro-image-preview",...}
```

### Key Files Explained

| File | What it does | Gemini Feature |
|---|---|---|
| `main.py` | WebSocket proxy between browser and Gemini Live API. Forwards PCM audio + JPEG frames upstream, streams audio chunks + transcripts downstream. Also handles Nano Banana image generation and ADK agent endpoints. | Live API, Image Gen |
| `agent.py` | Defines ADK agents: `ChatAgent` (freeform Q&A with 6 tools), `ReadingCoordinator` (ParallelAgent running 3 time-frame readers concurrently), `MonthlyCoordinator` (SequentialAgent: data fetch → format). Includes DatabaseSessionService with Postgres fallback. | ADK |
| `prompts.py` | Spatial Kundli prompt builder (maps house numbers to physical positions in the diamond grid), Live Guru system instruction (bakes birth chart data into context), ADK agent instructions with strict jargon-free rules. | Prompt Engineering |
| `tools.py` | 9 FunctionTools that wrap REST calls to the private agent API. Each tool reads `birth_profile_id` from ADK session state automatically. Includes: signals, personality, temporal context, RAG search, intent detection, memory. | ADK Tools |
| `callbacks.py` | `before_model_callback` logs prompt size. `after_model_callback` detects and replaces astrology jargon (planet names, sign names, house numbers) with plain English. `before/after_tool_callback` logs timing and errors. | ADK Callbacks |
| `pcm-processor.js` | AudioWorklet that captures mic at 48kHz, downsamples to 16kHz, converts Float32→Int16 PCM, posts to main thread for WebSocket transmission. | Web Audio API |
| `playback-worklet.js` | AudioWorklet that receives Int16 PCM chunks from WebSocket, converts to Float32, queues them, and plays back as one continuous audio stream at 24kHz. Handles interruption via `clear` message. | Web Audio API |

---

## 🖥️ Proof of Google Cloud Deployment

**Cloud Run service:** `google-services-808950749957.us-central1.run.app`
![img.png](img.png)
The google-services container is deployed to Google Cloud Run. See the deployment proof recording linked above, which shows:
- Cloud Run service dashboard with active revisions
- Live logs showing Gemini API calls
- Health endpoint returning successfully from the Cloud Run URL

**Deployment commands** (automated, included in this repo):
```bash
# Build and push to Artifact Registry
gcloud builds submit ./google-services \
  --tag us-central1-docker.pkg.dev/astrologybot-prod/astrologybot/google-services:latest

# Deploy to Cloud Run
gcloud run deploy google-services \
  --image us-central1-docker.pkg.dev/astrologybot-prod/astrologybot/google-services:latest \
  --region us-central1 \
  --allow-unauthenticated \
  --port 8004 --memory 1Gi --timeout 300
```

---

## 🏗️ Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│  BROWSER (React)                                                 │
│                                                                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │ Mic      │  │ Camera   │  │ Speaker  │  │ React UI     │    │
│  │ PCM 16kHz│  │ JPEG 1fps│  │ PCM 24kHz│  │ Chat/Monthly │    │
│  │ Worklet  │  │          │  │ Worklet  │  │ About Me     │    │
│  └────┬─────┘  └────┬─────┘  └────▲─────┘  └──────┬───────┘    │
│       │              │             │               │             │
│       └──────┬───────┘             │               │             │
│         WSS  │              WSS    │          HTTPS │             │
└──────────────┼─────────────────────┼───────────────┼─────────────┘
               │                     │               │
               ▼                     │               ▼
┌──────────────────────────────────────────────────────────────────┐
│  NGINX (SSL termination on GCE VM)                                │
│  astrologybot.ai                                                  │
│                                                                    │
│  /ws/*  ──► Cloud Run (google-services)                           │
│  /api/* ──► Gateway :8002 (on VM)                                 │
│  /*     ──► Frontend :3000 (on VM)                                │
└──────┬───────────────────────────────────────┬────────────────────┘
       │                                       │
       ▼                                       ▼
┌────────────────────────┐  ┌──────────────────────────────────────┐
│  GOOGLE CLOUD RUN      │  │  GCE VM (e2-standard-4)              │
│                        │  │                                       │
│  google-services:8004  │  │  ┌─────────┐ ┌─────────┐            │
│  ┌──────────────────┐  │  │  │ Gateway │ │Frontend │            │
│  │ Gemini Live API  │  │  │  │ :8002   │ │ :3000   │            │
│  │  Audio+Video ↔   │  │  │  └────┬────┘ └─────────┘            │
│  │  Palm Reading    │  │  │       │                               │
│  ├──────────────────┤  │  │  ┌────▼────┐ ┌──────────────┐       │
│  │ Nano Banana      │  │  │  │ Agent   │ │ PostgreSQL   │       │
│  │  Chart Image Gen │  │  │  │ :8003   │ │ + pgvector   │       │
│  ├──────────────────┤  │  │  │         │ │ + Apache AGE │       │
│  │ ADK Agents       │──┼──┼─►│ Swiss   │ │              │       │
│  │  Chat/Reading/   │  │  │  │ Ephemeris│ │ RAG chunks   │       │
│  │  Monthly         │  │  │  │ RAG     │ │ Birth data   │       │
│  └──────────────────┘  │  │  └─────────┘ └──────────────┘       │
└────────────────────────┘  └──────────────────────────────────────┘

Models:
  gemini-2.5-flash-native-audio-preview-12-2025  → Live palm reading (audio+video in, audio out)
  gemini-3-pro-image-preview (Nano Banana)        → Birth chart image generation
  gemini-3.1-pro-preview                                → ADK chat, reading, monthly agents
```

---

## Gemini Models & Google Cloud Services

| Requirement | How we use it |
|---|---|
| **Gemini model** | 3 models: Live API for palm reading, Nano Banana for chart images, Flash for ADK agents |
| **Google GenAI SDK** | All Gemini API calls via `google-genai` — Live sessions, image generation, content generation |
| **ADK** | Multi-agent system: ParallelAgent (3 concurrent readers), SequentialAgent (monthly planner→writer), FunctionTools (9 tools), Callbacks (jargon filter) |
| **Google Cloud service** | Cloud Run (google-services), Compute Engine (VM for DB/agent/gateway/frontend), Artifact Registry (Docker images) |

---

## Bonus Points

- **Automated Cloud Deployment:** Build + deploy scripts included in this repo (see Deployment Proof section above)
- **Content:** [Blog post / video about building AstrologyBot](https://your-blog-link) — Created for the Gemini Live Agent Challenge #GeminiLiveAgentChallenge

---

## License

Built for the [Gemini Live Agent Challenge](https://geminiliveagentchallenge.devpost.com/).

This project is not open for commercial use. All rights reserved.
