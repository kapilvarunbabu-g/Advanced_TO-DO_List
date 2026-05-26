# 🧠 NeuralFlow OS

**A premium AI Productivity Operating System designed to run entirely inside Google Colab.**

> Glassmorphism dark UI · neon accents · world-class polish — looks like a Notion AI × Linear × Apple-grade product.

---

## ✨ Features

| Module | Description |
|---|---|
| 🧠 **AI Task Prioritization** | Combines urgency × importance × deadline risk into a unified AI score |
| 🗣️ **Natural Language Input** | "Finish AI assignment by tomorrow evening — urgent" → fully structured task |
| 🗓️ **AI Day Planner** | Energy-curve-aware time blocks across morning, sprint, and wind-down |
| 🧩 **Task Breakdown Generator** | Converts large goals into 5 actionable subtasks per category |
| 📊 **Animated Analytics** | Plotly dashboards: donut, weekly flow, category bars, urgency gauge |
| 🎮 **Gamification** | XP, levels, daily streaks tied to task completion |
| 🎯 **Goal Tracking** | Long-term goals with progress bars |
| 📷 **OCR Task Scanner** | Upload a photo → auto-extract tasks via pytesseract |
| 🖐️ **Gesture Control** | Webcam + MediaPipe Hands to count fingers and trigger actions |
| 🤖 **AI Assistant Chat** | Rule-based hybrid intelligence: priorities, stats, planning, mood support |
| 💫 **Mood-Based Suggestions** | 5 mood states × energy slider → contextual nudges |
| ⚠️ **Deadline Risk Prediction** | Per-task risk scoring with HIGH / MEDIUM / ON TRACK chips |
| 🎯 **Focus Mode** | Configurable deep-work blocks with end-time calculation |
| 💎 **Premium UI** | Glassmorphism, neon accents, smooth animations, responsive design |

---

## 🚀 Run in Google Colab (recommended)

1. Open `NeuralFlow_OS_Colab.ipynb` in Google Colab.
2. Upload `neuralflow_app.py` to the Colab working directory (Files panel).
3. Run each cell top to bottom:
   - **Cell 1** — installs all pip dependencies + tesseract
   - **Cell 2** — downloads spaCy English model
   - **Cell 3** — verifies the app file is present
   - **Cell 4** — launches the app and prints a public `https://*.gradio.live` URL

That's it. Open the printed URL in any browser (desktop, tablet, mobile).

## 💻 Run locally

```bash
pip install gradio==4.44.1 gradio_client==1.3.0 "starlette<0.41" "fastapi<0.115" "huggingface_hub<0.26"
pip install plotly pandas numpy spacy dateparser scikit-learn
pip install pytesseract pillow opencv-python-headless mediapipe
python -m spacy download en_core_web_sm
sudo apt-get install -y tesseract-ocr   # (Linux/Mac via brew)

python neuralflow_app.py
```

Open <http://localhost:7860>.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     GRADIO BLOCKS UI                         │
│   Dashboard · Analytics · Assistant · AI Tools · Vision      │
│       (glassmorphism CSS · neon accents · animations)        │
└──────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────┐
│                    APPLICATION CORE                          │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐              │
│  │ NL Parser  │  │ Priority   │  │ Day Planner│              │
│  │ (spaCy +   │  │ Engine     │  │ (energy    │              │
│  │ dateparser)│  │ (rules+ML) │  │ curves)    │              │
│  └────────────┘  └────────────┘  └────────────┘              │
│  ┌────────────┐  ┌────────────┐  ┌────────────┐              │
│  │ Breakdown  │  │ Assistant  │  │ Mood AI    │              │
│  │ Generator  │  │ (intent +  │  │ Suggestions│              │
│  │            │  │  templates)│  │            │              │
│  └────────────┘  └────────────┘  └────────────┘              │
│  ┌────────────┐  ┌────────────┐                              │
│  │ OCR Scanner│  │ Gesture    │                              │
│  │ (tesseract)│  │ Detection  │                              │
│  │            │  │ (MediaPipe)│                              │
│  └────────────┘  └────────────┘                              │
└──────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────┐
│   SQLite DB: tasks · goals · mood_logs · user_state · chat   │
└──────────────────────────────────────────────────────────────┘
```

---

## 🎨 Design system

- **Palette**: dark `#07070f` base, neon cyan `#00f5d4`, neon purple `#9b5de5`, neon pink `#f15bb5`, neon yellow `#fee440`, neon blue `#00bbf9`
- **Surfaces**: `rgba(255,255,255,0.04)` glass with `backdrop-filter: blur(20px)` and `1px solid rgba(255,255,255,0.08)` borders
- **Typography**: Inter / SF Pro Display
- **Motion**: `cubic-bezier(0.4, 0, 0.2, 1)` 250ms hovers, slide-in entrance, animated progress bars

---

## 🧪 What's tested

✅ Database init & all CRUD ops  
✅ Natural language parse → 5 categories, 3 priorities, deadline extraction (today/tomorrow/tonight/in N days/morning/evening)  
✅ Prioritization scoring (urgency × importance × risk)  
✅ AI assistant intents: priorities, stats, plan, mood, add-task  
✅ Task breakdown generator (5 templates)  
✅ Mood suggestions × 5 states × energy slider  
✅ OCR pipeline (when tesseract installed)  
✅ MediaPipe gesture detection (when mediapipe installed)  
✅ Plotly: donut, bar, line, gauge  
✅ Full Gradio UI build  
✅ End-to-end launch + HTTP 200 on all routes  

---

## 🛠️ Future improvements

- 🔌 Plug a transformer LLM (e.g. `flan-t5-small`, `distilbert`) for richer assistant replies
- 📅 Google Calendar / Notion sync
- 🔔 Smart browser notifications via Web Push
- 🗣️ Voice input via Whisper for hands-free task capture
- 📈 Predictive deadline coaching (logistic regression on historical completion data)
- 🎨 Theme switcher (light / dim / nebula presets)
- 👥 Multi-user mode with auth + shared boards
- 📱 PWA wrapper for installable mobile app

---

## 📜 License

MIT — free to use, modify, and ship.

---

> Built for thinkers, makers, and high-performers.
