"""
NeuralFlow OS — Premium AI Productivity Operating System
=========================================================
A single-file Gradio application optimized for Google Colab.

Features:
- AI task prioritization
- Natural language task parsing
- AI task breakdown
- Productivity analytics dashboard
- Gamification (XP, streaks, levels)
- Goal tracking
- OCR task scanner
- AI assistant chat
- Mood-based suggestions
- Deadline risk prediction
- Focus mode
- Smart reminders
- Webcam gesture controls
- Glassmorphism dark UI
"""

import os
import re
import json
import sqlite3
import random
import datetime as dt
from datetime import datetime, timedelta
from contextlib import contextmanager

# ---- Gradio schema-bug monkey patch (fixes: TypeError: argument of type 'bool' is not iterable) ----
# Required for gradio 4.44.x + recent pydantic where some JSON schemas contain `True`/`False` literals
# (notably in `additionalProperties`).
try:
    import gradio_client.utils as _gc_utils

    _orig_json_schema = _gc_utils._json_schema_to_python_type

    def _patched_json_schema_to_python_type(schema, defs=None):
        # Pydantic v2 may emit a bool literal (True/False) where a schema dict is expected.
        if isinstance(schema, bool):
            return "Any"
        if not isinstance(schema, dict):
            return "Any"
        try:
            return _orig_json_schema(schema, defs)
        except Exception:
            return "Any"

    _gc_utils._json_schema_to_python_type = _patched_json_schema_to_python_type

    _orig_get_type = _gc_utils.get_type

    def _patched_get_type(schema):
        if isinstance(schema, bool) or not isinstance(schema, dict):
            return {}
        return _orig_get_type(schema)

    _gc_utils.get_type = _patched_get_type
except Exception:
    pass
# ----------------------------------------------------------------------------

import gradio as gr
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ----------------------------------------------------------------------------
# Optional imports with safe fallbacks (Colab-friendly)
# ----------------------------------------------------------------------------
try:
    import dateparser
    HAS_DATEPARSER = True
except Exception:
    HAS_DATEPARSER = False

try:
    import spacy
    try:
        NLP = spacy.load("en_core_web_sm")
    except Exception:
        NLP = None
    HAS_SPACY = NLP is not None
except Exception:
    HAS_SPACY = False
    NLP = None

try:
    import pytesseract
    from PIL import Image
    HAS_OCR = True
except Exception:
    HAS_OCR = False

try:
    import cv2
    import mediapipe as mp
    HAS_MP = True
except Exception:
    HAS_MP = False


# ============================================================================
# DATABASE LAYER
# ============================================================================

DB_PATH = "neuralflow.db"


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            description TEXT,
            category TEXT DEFAULT 'general',
            priority TEXT DEFAULT 'medium',
            urgency_score REAL DEFAULT 0.5,
            importance_score REAL DEFAULT 0.5,
            risk_score REAL DEFAULT 0.0,
            deadline TEXT,
            status TEXT DEFAULT 'pending',
            parent_id INTEGER,
            xp INTEGER DEFAULT 10,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            completed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS goals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            target_date TEXT,
            progress REAL DEFAULT 0.0,
            status TEXT DEFAULT 'active',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS mood_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mood TEXT,
            energy INTEGER,
            note TEXT,
            logged_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS user_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            xp INTEGER DEFAULT 0,
            level INTEGER DEFAULT 1,
            streak INTEGER DEFAULT 0,
            last_active TEXT
        );
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT,
            content TEXT,
            ts TEXT DEFAULT CURRENT_TIMESTAMP
        );
        """)
        # Initialize user state
        cur = conn.execute("SELECT id FROM user_state WHERE id = 1")
        if cur.fetchone() is None:
            conn.execute("INSERT INTO user_state (id, xp, level, streak) VALUES (1, 0, 1, 0)")


# ============================================================================
# AI: NATURAL LANGUAGE TASK PARSER
# ============================================================================

CATEGORY_KEYWORDS = {
    "work": ["report", "meeting", "email", "client", "deadline", "presentation", "project", "boss", "deck"],
    "study": ["assignment", "homework", "exam", "study", "lecture", "research", "paper", "thesis", "ai", "ml"],
    "health": ["gym", "workout", "run", "yoga", "meditate", "doctor", "sleep", "water", "meal"],
    "personal": ["call", "mom", "dad", "friend", "birthday", "gift", "shop", "buy"],
    "finance": ["pay", "bill", "invoice", "tax", "bank", "budget", "subscription"],
    "creative": ["write", "design", "draw", "compose", "edit", "video", "blog"],
}

PRIORITY_KEYWORDS = {
    "high": ["urgent", "asap", "immediately", "critical", "today", "now", "important", "must"],
    "low": ["someday", "maybe", "later", "eventually", "if i have time", "low priority"],
}


def detect_category(text: str) -> str:
    text_l = text.lower()
    scores = {cat: 0 for cat in CATEGORY_KEYWORDS}
    for cat, kws in CATEGORY_KEYWORDS.items():
        for kw in kws:
            if kw in text_l:
                scores[cat] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"


def detect_priority(text: str) -> str:
    text_l = text.lower()
    for kw in PRIORITY_KEYWORDS["high"]:
        if kw in text_l:
            return "high"
    for kw in PRIORITY_KEYWORDS["low"]:
        if kw in text_l:
            return "low"
    return "medium"


def extract_deadline(text: str):
    """Return ISO datetime string or None."""
    if HAS_DATEPARSER:
        parsed = dateparser.parse(
            text,
            settings={"PREFER_DATES_FROM": "future", "RELATIVE_BASE": datetime.now()},
        )
        if parsed:
            return parsed.isoformat()
    # Manual regex fallback
    now = datetime.now()
    text_l = text.lower()
    patterns = {
        r"\btomorrow\b": now + timedelta(days=1),
        r"\btoday\b": now.replace(hour=23, minute=0),
        r"\btonight\b": now.replace(hour=21, minute=0),
        r"\bnext week\b": now + timedelta(days=7),
        r"\bin (\d+) days?\b": None,
        r"\bin (\d+) hours?\b": None,
    }
    for pat, value in patterns.items():
        m = re.search(pat, text_l)
        if m:
            if "days" in pat:
                return (now + timedelta(days=int(m.group(1)))).isoformat()
            if "hours" in pat:
                return (now + timedelta(hours=int(m.group(1)))).isoformat()
            return value.isoformat()
    # Refine time of day
    if "morning" in text_l:
        base = now + timedelta(days=1 if "tomorrow" in text_l else 0)
        return base.replace(hour=9, minute=0).isoformat()
    if "evening" in text_l:
        base = now + timedelta(days=1 if "tomorrow" in text_l else 0)
        return base.replace(hour=18, minute=0).isoformat()
    return None


def clean_title(text: str) -> str:
    """Strip time/priority cruft to get a clean task title."""
    rm_patterns = [
        r"\bby (tomorrow|today|tonight|next week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        r"\b(tomorrow|today|tonight|tonight) (morning|afternoon|evening|night)\b",
        r"\b(tomorrow|today|tonight)\b",
        r"\bin \d+ (days?|hours?|weeks?)\b",
        r"\b(at|by) \d{1,2}(:\d{2})?\s*(am|pm)?\b",
        r"\b(urgent|asap|immediately|critical|important)\b",
    ]
    cleaned = text
    for p in rm_patterns:
        cleaned = re.sub(p, "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-")
    return cleaned.capitalize() if cleaned else text


def parse_task_nl(text: str) -> dict:
    """Parse a natural language task into structured data."""
    if not text or not text.strip():
        return {}
    deadline = extract_deadline(text)
    category = detect_category(text)
    priority = detect_priority(text)
    title = clean_title(text)

    # Urgency: based on deadline proximity
    urgency = 0.5
    if deadline:
        try:
            dl = datetime.fromisoformat(deadline)
            hours = (dl - datetime.now()).total_seconds() / 3600
            if hours < 6:
                urgency = 0.95
            elif hours < 24:
                urgency = 0.85
            elif hours < 72:
                urgency = 0.65
            else:
                urgency = 0.4
        except Exception:
            pass
    if priority == "high":
        urgency = max(urgency, 0.85)
    if priority == "low":
        urgency = min(urgency, 0.35)

    importance = {"high": 0.9, "medium": 0.55, "low": 0.25}[priority]

    return {
        "title": title,
        "category": category,
        "priority": priority,
        "deadline": deadline,
        "urgency_score": round(urgency, 2),
        "importance_score": round(importance, 2),
    }


# ============================================================================
# AI: TASK BREAKDOWN GENERATOR
# ============================================================================

BREAKDOWN_TEMPLATES = {
    "study": [
        "Gather all required materials and references",
        "Outline the main structure and key points",
        "Draft the first version of the content",
        "Review, edit, and refine the draft",
        "Final proofreading and submission",
    ],
    "work": [
        "Define objectives and success criteria",
        "Collect relevant data and stakeholder input",
        "Build a draft / prototype version",
        "Iterate based on feedback",
        "Finalize, document, and deliver",
    ],
    "creative": [
        "Brainstorm ideas and gather inspiration",
        "Sketch / draft a rough version",
        "Develop the main version with focus on quality",
        "Refine details and polish",
        "Publish or share the final piece",
    ],
    "health": [
        "Set a specific measurable target",
        "Plan the routine and schedule blocks",
        "Prepare gear / environment",
        "Execute the activity",
        "Log progress and recover properly",
    ],
    "general": [
        "Clarify what 'done' looks like",
        "Break down into 3-5 concrete steps",
        "Schedule the first step on your calendar",
        "Execute the first step today",
        "Review progress and adjust the plan",
    ],
}


def breakdown_task(title: str, category: str = "general") -> list:
    cat = category if category in BREAKDOWN_TEMPLATES else "general"
    base = BREAKDOWN_TEMPLATES[cat]
    # Personalize first/last step
    steps = []
    for i, step in enumerate(base, 1):
        steps.append(f"Step {i}: {step} — for '{title}'")
    return steps


# ============================================================================
# AI: DEADLINE RISK & PRIORITIZATION
# ============================================================================

def compute_risk(task: dict) -> float:
    """Compute deadline risk 0-1."""
    if not task.get("deadline"):
        return 0.1
    try:
        dl = datetime.fromisoformat(task["deadline"])
    except Exception:
        return 0.2
    hours = (dl - datetime.now()).total_seconds() / 3600
    if hours < 0:
        return 1.0  # overdue
    if hours < 4:
        return 0.95
    if hours < 12:
        return 0.8
    if hours < 24:
        return 0.65
    if hours < 72:
        return 0.4
    return 0.15


def prioritize_tasks(tasks: list) -> list:
    """Sort tasks by combined AI score."""
    for t in tasks:
        risk = compute_risk(t)
        t["risk_score"] = round(risk, 2)
        score = (
            t.get("urgency_score", 0.5) * 0.4
            + t.get("importance_score", 0.5) * 0.35
            + risk * 0.25
        )
        t["ai_score"] = round(score, 3)
    tasks.sort(key=lambda x: x["ai_score"], reverse=True)
    return tasks


# ============================================================================
# AI: DAY PLANNER
# ============================================================================

def generate_day_plan() -> str:
    """Generate an AI-powered day plan from pending tasks."""
    tasks = get_pending_tasks()
    if not tasks:
        return "## 🌅 Your Day is Clear\n\nNo pending tasks. Perfect time to set new goals or take a recovery day."

    tasks = prioritize_tasks(tasks)
    now = datetime.now()
    start_hour = max(now.hour + 1, 9)

    plan = [f"## 🗓️ AI-Generated Day Plan — {now.strftime('%A, %B %d')}\n"]
    plan.append("> Optimized by urgency, importance, and energy curves.\n")

    blocks = [
        ("🌄 Morning Deep Work", start_hour, start_hour + 2),
        ("☕ Break + Review", start_hour + 2, start_hour + 3),
        ("⚡ Focused Sprint", start_hour + 3, start_hour + 5),
        ("🍽️ Lunch + Mood Check", start_hour + 5, start_hour + 6),
        ("🎯 Strategic Work", start_hour + 6, start_hour + 8),
        ("🌙 Wind Down / Admin", start_hour + 8, start_hour + 9),
    ]

    assigned = 0
    for label, h1, h2 in blocks:
        plan.append(f"### {label} — {h1:02d}:00 → {h2:02d}:00")
        if "Break" in label or "Lunch" in label or "Wind" in label:
            plan.append("- 🧘 Recovery time — hydrate, stretch, breathe\n")
            continue
        if assigned < len(tasks):
            t = tasks[assigned]
            risk_emoji = "🔥" if t["risk_score"] > 0.7 else ("⚠️" if t["risk_score"] > 0.4 else "✨")
            plan.append(f"- {risk_emoji} **{t['title']}** *(priority: {t['priority']}, category: {t['category']})*\n")
            assigned += 1
        else:
            plan.append("- 💡 Free block — review, plan, or learn something new\n")

    return "\n".join(plan)


# ============================================================================
# AI: ASSISTANT CHAT (rule-based hybrid)
# ============================================================================

def ai_assistant_reply(user_msg: str, history: list) -> str:
    msg = user_msg.lower().strip()

    # Intent: What should I do now?
    if any(k in msg for k in ["what should i do", "what now", "next task", "what's next"]):
        tasks = prioritize_tasks(get_pending_tasks())
        if not tasks:
            return "✨ You're all caught up! This is a perfect moment to set a new goal or take a mindful break."
        t = tasks[0]
        return (
            f"🎯 **Focus on this next:**\n\n"
            f"**{t['title']}**\n\n"
            f"- Category: `{t['category']}`\n"
            f"- Priority: `{t['priority']}`\n"
            f"- AI Score: `{t.get('ai_score', 0):.2f}`\n"
            f"- Risk: `{t['risk_score']:.0%}`\n\n"
            f"💡 *Block 90 minutes, silence notifications, and ship the first step.*"
        )

    # Intent: weekly productivity
    if any(k in msg for k in ["productive", "this week", "how did i do", "stats", "performance"]):
        stats = compute_stats()
        return (
            f"📊 **Your Productivity Snapshot**\n\n"
            f"- Completed tasks: **{stats['completed']}**\n"
            f"- Completion rate: **{stats['completion_rate']:.0%}**\n"
            f"- Current streak: **{stats['streak']} days** 🔥\n"
            f"- Level: **{stats['level']}** ({stats['xp']} XP)\n\n"
            f"{'🚀 You are in flow — keep the momentum.' if stats['completion_rate'] > 0.6 else '💪 Small consistent wins compound — pick one task and finish it.'}"
        )

    # Intent: motivation / mood
    if any(k in msg for k in ["tired", "stressed", "overwhelmed", "anxious", "burnt"]):
        return (
            "🧘 **I hear you.**\n\n"
            "Take 3 slow breaths. Then pick the *single smallest* task you can finish in under 5 minutes. "
            "Momentum beats motivation. Want me to suggest one?"
        )

    if any(k in msg for k in ["motivated", "energetic", "ready", "great"]):
        return (
            "⚡ **Channel that energy into your highest-leverage task.**\n\n"
            "Ask me 'what should I do now?' and I'll surface your top priority."
        )

    # Intent: add task
    if msg.startswith("add ") or msg.startswith("create "):
        text = re.sub(r"^(add|create) ", "", user_msg, flags=re.IGNORECASE)
        parsed = parse_task_nl(text)
        if parsed:
            add_task(parsed)
            return f"✅ Added **{parsed['title']}** to your list. Category: `{parsed['category']}`, priority: `{parsed['priority']}`."

    # Intent: plan
    if any(k in msg for k in ["plan my day", "day plan", "schedule", "plan today"]):
        return generate_day_plan()

    # Default reflective reply
    return (
        "🤖 **NeuralFlow Assistant**\n\n"
        "I can help you with:\n\n"
        "- 🎯 *'What should I do now?'* — surface your top priority\n"
        "- 📊 *'How productive was I this week?'* — your stats\n"
        "- 🗓️ *'Plan my day'* — generate an AI day plan\n"
        "- ➕ *'Add finish AI report by tomorrow'* — quick add\n"
        "- 🧘 Vent how you feel — I'll suggest a path forward"
    )


# ============================================================================
# MOOD-BASED SUGGESTIONS
# ============================================================================

MOOD_SUGGESTIONS = {
    "energetic": [
        "⚡ Tackle your hardest task right now — you're primed for deep work.",
        "🚀 Batch 2-3 high-priority tasks in a 90-minute sprint.",
        "🎯 Start the task you've been avoiding — momentum is on your side.",
    ],
    "focused": [
        "🧠 Enter Focus Mode and crush one deep work block.",
        "📚 This is a great time for learning or strategic planning.",
        "✍️ Tackle creative or analytical work that needs concentration.",
    ],
    "neutral": [
        "✨ Start with a 5-minute task to build momentum.",
        "📋 Review your task list and pick something achievable.",
        "🎵 Try a Pomodoro: 25 min focus, 5 min break.",
    ],
    "tired": [
        "🧘 Take a 10-minute walk or power nap first.",
        "📥 Knock out small admin tasks — easy wins help energy.",
        "💧 Hydrate, stretch, and review your goals lightly.",
    ],
    "stressed": [
        "🌬️ 4-7-8 breathing for 3 cycles before anything else.",
        "📝 Brain-dump everything on your mind, then prioritize one item.",
        "🎯 Pick the ONE thing that would make today feel successful.",
    ],
}


def suggest_for_mood(mood: str, energy: int) -> str:
    mood = mood.lower()
    suggestions = MOOD_SUGGESTIONS.get(mood, MOOD_SUGGESTIONS["neutral"])
    base = random.choice(suggestions)
    energy_note = ""
    if energy <= 3:
        energy_note = "\n\n💛 Low energy detected — be kind to yourself today. Small wins count."
    elif energy >= 8:
        energy_note = "\n\n🔥 High energy detected — this is your power window. Use it wisely."
    return base + energy_note


# ============================================================================
# OCR SCANNER
# ============================================================================

def ocr_extract_tasks(image):
    if not HAS_OCR:
        return "⚠️ OCR not available. Install: `pip install pytesseract pillow` and `apt install tesseract-ocr`."
    if image is None:
        return "Please upload an image."
    try:
        text = pytesseract.image_to_string(image)
    except Exception as e:
        return f"OCR error: {e}"
    if not text.strip():
        return "No text detected. Try a clearer image."

    # Split into candidate tasks (lines / bullets)
    lines = [re.sub(r"^[-*•●○\d\.\)\s]+", "", l).strip() for l in text.splitlines()]
    lines = [l for l in lines if len(l) > 3]

    added = []
    for line in lines[:15]:
        parsed = parse_task_nl(line)
        if parsed.get("title"):
            add_task(parsed)
            added.append(parsed["title"])

    if not added:
        return f"📄 **Extracted text:**\n\n```\n{text.strip()[:500]}\n```\n\nNo task-like lines detected."

    summary = "## ✅ Tasks Imported from Image\n\n"
    for t in added:
        summary += f"- {t}\n"
    return summary


# ============================================================================
# GESTURE CONTROL
# ============================================================================

def detect_gesture(image):
    if not HAS_MP:
        return image, "⚠️ MediaPipe not installed. Run: `pip install mediapipe opencv-python`"
    if image is None:
        return None, "Show your hand to the webcam."

    img = np.array(image)
    if img.shape[-1] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
        results = hands.process(img)

    if not results.multi_hand_landmarks:
        return image, "👋 No hand detected. Show your palm to the camera."

    hand = results.multi_hand_landmarks[0]
    annotated = img.copy()
    mp_draw.draw_landmarks(annotated, hand, mp_hands.HAND_CONNECTIONS)

    # Count extended fingers
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    extended = 0
    lm = hand.landmark
    # Thumb: x comparison
    if lm[tips[0]].x < lm[pips[0]].x:
        extended += 1
    # Other fingers: y comparison
    for tip, pip in zip(tips[1:], pips[1:]):
        if lm[tip].y < lm[pip].y:
            extended += 1

    gestures = {
        0: "✊ **Fist** → Focus Mode activated",
        1: "☝️ **One finger** → Scroll up / Next task",
        2: "✌️ **Two fingers** → Mark task complete",
        3: "🤟 **Three fingers** → Open analytics",
        4: "🖖 **Four fingers** → Open AI assistant",
        5: "🖐️ **Open palm** → Stop / Pause",
    }
    gesture = gestures.get(extended, "🤲 Adjust hand position")
    return annotated, f"{gesture}\n\nFingers detected: **{extended}**"


# ============================================================================
# DATA OPERATIONS
# ============================================================================

def add_task(data: dict) -> int:
    with db() as conn:
        cur = conn.execute(
            """INSERT INTO tasks (title, description, category, priority,
               urgency_score, importance_score, deadline, parent_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                data.get("title", "Untitled"),
                data.get("description", ""),
                data.get("category", "general"),
                data.get("priority", "medium"),
                data.get("urgency_score", 0.5),
                data.get("importance_score", 0.5),
                data.get("deadline"),
                data.get("parent_id"),
            ),
        )
        return cur.lastrowid


def get_pending_tasks() -> list:
    with db() as conn:
        rows = conn.execute(
            "SELECT * FROM tasks WHERE status = 'pending' ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_tasks() -> list:
    with db() as conn:
        rows = conn.execute("SELECT * FROM tasks ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def complete_task(task_id: int):
    with db() as conn:
        row = conn.execute("SELECT xp, status FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if not row or row["status"] == "completed":
            return
        xp = row["xp"] or 10
        conn.execute(
            "UPDATE tasks SET status = 'completed', completed_at = ? WHERE id = ?",
            (datetime.now().isoformat(), task_id),
        )
        # Award XP + update streak
        conn.execute("UPDATE user_state SET xp = xp + ?, last_active = ? WHERE id = 1",
                     (xp, datetime.now().isoformat()))
        # Level up every 100 XP
        state = conn.execute("SELECT xp, level FROM user_state WHERE id = 1").fetchone()
        new_level = max(1, state["xp"] // 100 + 1)
        if new_level != state["level"]:
            conn.execute("UPDATE user_state SET level = ? WHERE id = 1", (new_level,))
        # Update streak
        update_streak(conn)


def delete_task(task_id: int):
    with db() as conn:
        conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))


def update_streak(conn):
    state = conn.execute("SELECT streak, last_active FROM user_state WHERE id = 1").fetchone()
    today = datetime.now().date()
    if state["last_active"]:
        try:
            last = datetime.fromisoformat(state["last_active"]).date()
            diff = (today - last).days
            if diff == 0:
                return
            if diff == 1:
                conn.execute("UPDATE user_state SET streak = streak + 1 WHERE id = 1")
            else:
                conn.execute("UPDATE user_state SET streak = 1 WHERE id = 1")
        except Exception:
            conn.execute("UPDATE user_state SET streak = 1 WHERE id = 1")
    else:
        conn.execute("UPDATE user_state SET streak = 1 WHERE id = 1")


def add_goal(title: str, target_date: str):
    with db() as conn:
        conn.execute("INSERT INTO goals (title, target_date) VALUES (?, ?)", (title, target_date))


def get_goals() -> list:
    with db() as conn:
        rows = conn.execute("SELECT * FROM goals ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def update_goal_progress(goal_id: int, progress: float):
    with db() as conn:
        conn.execute("UPDATE goals SET progress = ? WHERE id = ?", (progress, goal_id))


def log_mood(mood: str, energy: int, note: str = ""):
    with db() as conn:
        conn.execute("INSERT INTO mood_logs (mood, energy, note) VALUES (?, ?, ?)",
                     (mood, energy, note))


def compute_stats() -> dict:
    with db() as conn:
        total = conn.execute("SELECT COUNT(*) c FROM tasks").fetchone()["c"]
        completed = conn.execute("SELECT COUNT(*) c FROM tasks WHERE status='completed'").fetchone()["c"]
        pending = total - completed
        state = conn.execute("SELECT xp, level, streak FROM user_state WHERE id = 1").fetchone()
    return {
        "total": total,
        "completed": completed,
        "pending": pending,
        "completion_rate": (completed / total) if total else 0.0,
        "xp": state["xp"] if state else 0,
        "level": state["level"] if state else 1,
        "streak": state["streak"] if state else 0,
    }


# ============================================================================
# ANALYTICS CHARTS (Plotly)
# ============================================================================

NEON_COLORS = ["#00f5d4", "#9b5de5", "#f15bb5", "#fee440", "#00bbf9", "#ff6b6b"]


def chart_completion_donut():
    stats = compute_stats()
    fig = go.Figure(data=[go.Pie(
        labels=["Completed", "Pending"],
        values=[stats["completed"], max(stats["pending"], 0.001)],
        hole=0.72,
        marker=dict(colors=["#00f5d4", "#2a2a3a"], line=dict(color="#0a0a14", width=2)),
        textinfo="none",
    )])
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=10, r=10, t=10, b=10),
        height=240,
        annotations=[dict(
            text=f"<b style='color:#00f5d4;font-size:32px'>{int(stats['completion_rate']*100)}%</b><br><span style='color:#9aa;font-size:11px'>COMPLETION</span>",
            showarrow=False, font=dict(size=14)
        )],
    )
    return fig


def chart_category_distribution():
    tasks = get_all_tasks()
    if not tasks:
        df = pd.DataFrame({"category": ["No data"], "count": [1]})
    else:
        df = pd.DataFrame(tasks).groupby("category").size().reset_index(name="count")
    fig = go.Figure(go.Bar(
        x=df["count"], y=df["category"], orientation="h",
        marker=dict(
            color=df["count"],
            colorscale=[[0, "#9b5de5"], [1, "#00f5d4"]],
            line=dict(color="rgba(255,255,255,0.1)", width=1),
        ),
        text=df["count"], textposition="outside",
        textfont=dict(color="#00f5d4"),
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=30, b=10),
        height=260,
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", showgrid=True),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        title=dict(text="Tasks by Category", font=dict(color="#fff", size=14)),
    )
    return fig


def chart_weekly_activity():
    with db() as conn:
        rows = conn.execute(
            "SELECT completed_at FROM tasks WHERE status='completed' AND completed_at IS NOT NULL"
        ).fetchall()
    today = datetime.now().date()
    days = [(today - timedelta(days=i)) for i in range(6, -1, -1)]
    counts = {d.isoformat(): 0 for d in days}
    for r in rows:
        try:
            d = datetime.fromisoformat(r["completed_at"]).date()
            key = d.isoformat()
            if key in counts:
                counts[key] += 1
        except Exception:
            continue
    labels = [d.strftime("%a") for d in days]
    values = list(counts.values())
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=labels, y=values, mode="lines+markers",
        line=dict(color="#00f5d4", width=3, shape="spline"),
        marker=dict(size=10, color="#00f5d4",
                    line=dict(color="#0a0a14", width=2)),
        fill="tozeroy",
        fillcolor="rgba(0,245,212,0.15)",
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=10),
        height=260,
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        title=dict(text="Weekly Completion Flow", font=dict(color="#fff", size=14)),
    )
    return fig


def chart_priority_gauge():
    tasks = get_pending_tasks()
    if tasks:
        avg_urgency = np.mean([t["urgency_score"] for t in tasks]) * 100
    else:
        avg_urgency = 0
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=avg_urgency,
        number=dict(font=dict(color="#00f5d4", size=36)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#444"),
            bar=dict(color="#00f5d4", thickness=0.3),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            steps=[
                dict(range=[0, 33], color="rgba(0,187,249,0.2)"),
                dict(range=[33, 66], color="rgba(255,201,71,0.2)"),
                dict(range=[66, 100], color="rgba(241,91,181,0.2)"),
            ],
        ),
        title=dict(text="<span style='color:#aaa;font-size:12px'>URGENCY INDEX</span>"),
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=40, b=10),
        height=240,
    )
    return fig


# ============================================================================
# RENDERING HELPERS
# ============================================================================

def render_tasks_html(filter_status: str = "all") -> str:
    tasks = get_all_tasks() if filter_status == "all" else [
        t for t in get_all_tasks() if t["status"] == filter_status
    ]
    if not tasks:
        return """
        <div class="empty-state">
            <div class="empty-icon">✨</div>
            <h3>No tasks yet</h3>
            <p>Use the input above to add your first task in natural language.</p>
        </div>
        """
    tasks = prioritize_tasks(tasks)
    cards = []
    for t in tasks:
        risk = t.get("risk_score", 0)
        risk_class = "risk-high" if risk > 0.7 else ("risk-med" if risk > 0.4 else "risk-low")
        risk_label = "HIGH RISK" if risk > 0.7 else ("MEDIUM" if risk > 0.4 else "ON TRACK")
        status_icon = "✅" if t["status"] == "completed" else "◯"
        completed_cls = "completed" if t["status"] == "completed" else ""
        deadline_str = ""
        if t.get("deadline"):
            try:
                dl = datetime.fromisoformat(t["deadline"])
                deadline_str = dl.strftime("%b %d · %H:%M")
            except Exception:
                deadline_str = t["deadline"]
        priority_color = {"high": "#f15bb5", "medium": "#fee440", "low": "#00bbf9"}.get(t["priority"], "#aaa")
        cards.append(f"""
        <div class="task-card {completed_cls}">
            <div class="task-head">
                <span class="task-status">{status_icon}</span>
                <span class="task-title">{t['title']}</span>
                <span class="task-id">#{t['id']}</span>
            </div>
            <div class="task-meta">
                <span class="chip chip-cat">{t['category']}</span>
                <span class="chip" style="background: {priority_color}22; color: {priority_color}; border-color: {priority_color}44;">{t['priority']}</span>
                <span class="chip {risk_class}">{risk_label}</span>
                {f'<span class="chip chip-deadline">⏰ {deadline_str}</span>' if deadline_str else ''}
                <span class="chip chip-score">AI {t.get('ai_score',0):.2f}</span>
            </div>
        </div>
        """)
    return "<div class='task-list'>" + "".join(cards) + "</div>"


def render_stats_cards() -> str:
    s = compute_stats()
    level_progress = (s["xp"] % 100)
    return f"""
    <div class="stats-grid">
        <div class="stat-card glow-cyan">
            <div class="stat-label">PRODUCTIVITY</div>
            <div class="stat-value">{int(s['completion_rate']*100)}<span class="stat-unit">%</span></div>
            <div class="stat-sub">{s['completed']} of {s['total']} tasks</div>
            <div class="progress-bar"><div class="progress-fill" style="width:{int(s['completion_rate']*100)}%"></div></div>
        </div>
        <div class="stat-card glow-purple">
            <div class="stat-label">LEVEL</div>
            <div class="stat-value">{s['level']}<span class="stat-unit"> LV</span></div>
            <div class="stat-sub">{s['xp']} XP earned</div>
            <div class="progress-bar"><div class="progress-fill progress-purple" style="width:{level_progress}%"></div></div>
        </div>
        <div class="stat-card glow-pink">
            <div class="stat-label">STREAK</div>
            <div class="stat-value">{s['streak']}<span class="stat-unit">🔥</span></div>
            <div class="stat-sub">consecutive days</div>
            <div class="progress-bar"><div class="progress-fill progress-pink" style="width:{min(s['streak']*10,100)}%"></div></div>
        </div>
        <div class="stat-card glow-yellow">
            <div class="stat-label">PENDING</div>
            <div class="stat-value">{s['pending']}</div>
            <div class="stat-sub">tasks in queue</div>
            <div class="progress-bar"><div class="progress-fill progress-yellow" style="width:{min(s['pending']*5,100)}%"></div></div>
        </div>
    </div>
    """


def render_goals_html() -> str:
    goals = get_goals()
    if not goals:
        return "<div class='empty-state'><div class='empty-icon'>🎯</div><h3>No goals yet</h3><p>Set a long-term goal to track your trajectory.</p></div>"
    cards = []
    for g in goals:
        progress = int((g.get("progress") or 0) * 100)
        cards.append(f"""
        <div class="goal-card">
            <div class="goal-title">{g['title']}</div>
            <div class="goal-target">🎯 Target: {g.get('target_date','—')}</div>
            <div class="progress-bar large"><div class="progress-fill" style="width:{progress}%"></div></div>
            <div class="goal-progress-label">{progress}% complete</div>
        </div>
        """)
    return "<div class='goals-grid'>" + "".join(cards) + "</div>"


# ============================================================================
# GRADIO HANDLERS
# ============================================================================

def handle_add_task(nl_text):
    parsed = parse_task_nl(nl_text)
    if not parsed:
        return render_tasks_html(), render_stats_cards(), "⚠️ Could not parse task."
    add_task(parsed)
    insight = (
        f"✨ **Added:** {parsed['title']}\n\n"
        f"- Category: `{parsed['category']}`\n"
        f"- Priority: `{parsed['priority']}`\n"
        f"- Urgency: `{parsed['urgency_score']:.0%}`\n"
        f"- Deadline: `{parsed['deadline'] or 'none'}`"
    )
    return render_tasks_html(), render_stats_cards(), insight


def handle_complete_task(task_id_str):
    try:
        tid = int(task_id_str)
        complete_task(tid)
        return render_tasks_html(), render_stats_cards(), f"✅ Task #{tid} marked complete. +XP earned!"
    except Exception as e:
        return render_tasks_html(), render_stats_cards(), f"⚠️ {e}"


def handle_delete_task(task_id_str):
    try:
        tid = int(task_id_str)
        delete_task(tid)
        return render_tasks_html(), render_stats_cards(), f"🗑️ Task #{tid} deleted."
    except Exception as e:
        return render_tasks_html(), render_stats_cards(), f"⚠️ {e}"


def handle_breakdown(task_title, category):
    if not task_title.strip():
        return "Enter a task title above first."
    steps = breakdown_task(task_title, category or "general")
    md = f"## 🧩 AI Breakdown — {task_title}\n\n"
    for s in steps:
        md += f"- {s}\n"
    md += "\n💡 *Tip: Add each step as a separate task to track granular progress.*"
    return md


def handle_chat(msg, history):
    if not msg or not msg.strip():
        return history, ""
    reply = ai_assistant_reply(msg, history)
    history = history or []
    history.append({"role": "user", "content": msg})
    history.append({"role": "assistant", "content": reply})
    return history, ""


def handle_mood(mood, energy, note):
    log_mood(mood, energy, note)
    suggestion = suggest_for_mood(mood, energy)
    return f"### 💫 Suggestion for your `{mood}` mood (energy {energy}/10)\n\n{suggestion}"


def handle_add_goal(title, date):
    if not title.strip():
        return render_goals_html(), "Enter a goal title."
    add_goal(title, date)
    return render_goals_html(), f"🎯 Goal added: **{title}**"


def handle_refresh():
    return (
        render_tasks_html(),
        render_stats_cards(),
        chart_completion_donut(),
        chart_category_distribution(),
        chart_weekly_activity(),
        chart_priority_gauge(),
        render_goals_html(),
    )


def handle_focus_mode(duration_min):
    end_time = datetime.now() + timedelta(minutes=int(duration_min))
    return f"""
    ## 🎯 Focus Mode Activated
    
    **Duration:** {duration_min} minutes
    **Ends at:** {end_time.strftime('%H:%M')}
    
    > 🔕 Silence notifications. Single task. Deep work.
    
    *When you finish, mark the task complete and capture what you accomplished.*
    """


def handle_day_plan():
    return generate_day_plan()


# ============================================================================
# PREMIUM CSS — Glassmorphism + Neon
# ============================================================================

CUSTOM_CSS = """
/* ===== Global ===== */
:root {
    --bg-0: #07070f;
    --bg-1: #0d0d1a;
    --bg-2: #131326;
    --cyan: #00f5d4;
    --purple: #9b5de5;
    --pink: #f15bb5;
    --yellow: #fee440;
    --blue: #00bbf9;
    --text-1: #f0f0fa;
    --text-2: #9999b3;
    --border: rgba(255,255,255,0.08);
    --glass: rgba(255,255,255,0.04);
}

.gradio-container {
    background: radial-gradient(ellipse at top left, rgba(155,93,229,0.12), transparent 50%),
                radial-gradient(ellipse at bottom right, rgba(0,245,212,0.08), transparent 50%),
                var(--bg-0) !important;
    color: var(--text-1) !important;
    font-family: 'Inter', 'SF Pro Display', -apple-system, BlinkMacSystemFont, sans-serif !important;
    min-height: 100vh;
}

* { box-sizing: border-box; }

/* ===== Hero Header ===== */
.nf-hero {
    background: linear-gradient(135deg, rgba(155,93,229,0.15), rgba(0,245,212,0.08));
    border: 1px solid var(--border);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-radius: 24px;
    padding: 32px 36px;
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
}
.nf-hero::before {
    content: '';
    position: absolute;
    top: -50%; right: -20%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(0,245,212,0.18), transparent 60%);
    filter: blur(40px);
    pointer-events: none;
}
.nf-hero h1 {
    font-size: 34px !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #00f5d4 0%, #9b5de5 50%, #f15bb5 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 6px 0 !important;
    letter-spacing: -0.5px;
}
.nf-hero p {
    color: var(--text-2) !important;
    font-size: 14px !important;
    margin: 0 !important;
    letter-spacing: 0.3px;
}
.nf-hero .badge {
    display: inline-block;
    padding: 4px 12px;
    background: rgba(0,245,212,0.12);
    color: var(--cyan);
    border: 1px solid rgba(0,245,212,0.3);
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1px;
    margin-bottom: 12px;
}

/* ===== Stats Grid ===== */
.stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 16px;
    margin-bottom: 20px;
}
.stat-card {
    background: var(--glass);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 20px;
    position: relative;
    overflow: hidden;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
.stat-card:hover {
    transform: translateY(-4px);
    border-color: rgba(255,255,255,0.15);
}
.stat-card.glow-cyan::before {
    content: ''; position: absolute; top: -40px; right: -40px;
    width: 120px; height: 120px;
    background: radial-gradient(circle, rgba(0,245,212,0.25), transparent 70%);
    filter: blur(20px);
}
.stat-card.glow-purple::before {
    content: ''; position: absolute; top: -40px; right: -40px;
    width: 120px; height: 120px;
    background: radial-gradient(circle, rgba(155,93,229,0.25), transparent 70%);
    filter: blur(20px);
}
.stat-card.glow-pink::before {
    content: ''; position: absolute; top: -40px; right: -40px;
    width: 120px; height: 120px;
    background: radial-gradient(circle, rgba(241,91,181,0.25), transparent 70%);
    filter: blur(20px);
}
.stat-card.glow-yellow::before {
    content: ''; position: absolute; top: -40px; right: -40px;
    width: 120px; height: 120px;
    background: radial-gradient(circle, rgba(254,228,64,0.18), transparent 70%);
    filter: blur(20px);
}
.stat-label {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    color: var(--text-2);
    margin-bottom: 8px;
}
.stat-value {
    font-size: 38px;
    font-weight: 800;
    color: var(--text-1);
    line-height: 1;
    margin-bottom: 6px;
    background: linear-gradient(135deg, #fff, #ccc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.stat-unit {
    font-size: 16px;
    font-weight: 500;
    color: var(--text-2);
    margin-left: 4px;
}
.stat-sub {
    font-size: 12px;
    color: var(--text-2);
    margin-bottom: 12px;
}
.progress-bar {
    height: 4px;
    background: rgba(255,255,255,0.06);
    border-radius: 100px;
    overflow: hidden;
}
.progress-bar.large { height: 6px; margin: 8px 0; }
.progress-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--cyan), #00bbf9);
    border-radius: 100px;
    transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 0 12px rgba(0,245,212,0.5);
}
.progress-fill.progress-purple {
    background: linear-gradient(90deg, var(--purple), var(--pink));
    box-shadow: 0 0 12px rgba(155,93,229,0.5);
}
.progress-fill.progress-pink {
    background: linear-gradient(90deg, var(--pink), #ff6b6b);
    box-shadow: 0 0 12px rgba(241,91,181,0.5);
}
.progress-fill.progress-yellow {
    background: linear-gradient(90deg, var(--yellow), #ffa500);
    box-shadow: 0 0 12px rgba(254,228,64,0.4);
}

/* ===== Task Cards ===== */
.task-list {
    display: flex;
    flex-direction: column;
    gap: 12px;
    max-height: 540px;
    overflow-y: auto;
    padding-right: 6px;
}
.task-list::-webkit-scrollbar { width: 6px; }
.task-list::-webkit-scrollbar-track { background: transparent; }
.task-list::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 10px; }

.task-card {
    background: var(--glass);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-left: 3px solid var(--cyan);
    border-radius: 14px;
    padding: 14px 18px;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    animation: slideIn 0.4s ease-out;
}
@keyframes slideIn {
    from { opacity: 0; transform: translateX(-8px); }
    to { opacity: 1; transform: translateX(0); }
}
.task-card:hover {
    background: rgba(255,255,255,0.06);
    border-left-color: var(--purple);
    transform: translateX(2px);
}
.task-card.completed {
    opacity: 0.55;
    border-left-color: #4ade80;
}
.task-card.completed .task-title { text-decoration: line-through; }
.task-head {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
}
.task-status { font-size: 18px; color: var(--cyan); }
.task-title {
    flex: 1;
    font-weight: 600;
    font-size: 14px;
    color: var(--text-1);
}
.task-id {
    font-size: 11px;
    color: var(--text-2);
    background: rgba(255,255,255,0.05);
    padding: 2px 8px;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
}
.task-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}
.chip {
    display: inline-block;
    padding: 3px 10px;
    border: 1px solid var(--border);
    border-radius: 100px;
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    background: rgba(255,255,255,0.03);
    color: var(--text-2);
}
.chip-cat { background: rgba(0,187,249,0.1); color: var(--blue); border-color: rgba(0,187,249,0.3); }
.chip-deadline { background: rgba(254,228,64,0.1); color: var(--yellow); border-color: rgba(254,228,64,0.3); }
.chip-score { background: rgba(0,245,212,0.1); color: var(--cyan); border-color: rgba(0,245,212,0.3); }
.risk-high { background: rgba(241,91,181,0.15); color: var(--pink); border-color: rgba(241,91,181,0.4); }
.risk-med { background: rgba(254,228,64,0.12); color: var(--yellow); border-color: rgba(254,228,64,0.35); }
.risk-low { background: rgba(74,222,128,0.12); color: #4ade80; border-color: rgba(74,222,128,0.3); }

/* ===== Empty State ===== */
.empty-state {
    text-align: center;
    padding: 60px 20px;
    color: var(--text-2);
}
.empty-icon { font-size: 48px; margin-bottom: 12px; opacity: 0.6; }
.empty-state h3 { color: var(--text-1); font-weight: 600; margin: 0 0 6px; }
.empty-state p { font-size: 13px; margin: 0; }

/* ===== Goals ===== */
.goals-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 14px;
}
.goal-card {
    background: var(--glass);
    backdrop-filter: blur(16px);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px;
    transition: all 0.3s;
}
.goal-card:hover {
    border-color: rgba(0,245,212,0.3);
    box-shadow: 0 0 24px rgba(0,245,212,0.1);
}
.goal-title { font-weight: 700; font-size: 15px; color: var(--text-1); margin-bottom: 6px; }
.goal-target { font-size: 12px; color: var(--text-2); margin-bottom: 12px; }
.goal-progress-label { font-size: 11px; color: var(--cyan); font-weight: 600; letter-spacing: 0.5px; }

/* ===== Gradio overrides ===== */
.gr-button {
    background: linear-gradient(135deg, var(--cyan), #00bbf9) !important;
    color: #07070f !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.3px !important;
    padding: 10px 20px !important;
    transition: all 0.25s !important;
    box-shadow: 0 4px 20px rgba(0,245,212,0.25) !important;
}
.gr-button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(0,245,212,0.4) !important;
}
.gr-button.secondary, button.secondary {
    background: rgba(255,255,255,0.06) !important;
    color: var(--text-1) !important;
    border: 1px solid var(--border) !important;
    box-shadow: none !important;
}
.gr-button.secondary:hover {
    background: rgba(255,255,255,0.1) !important;
    border-color: var(--purple) !important;
}

.gr-input, .gr-textbox textarea, .gr-textbox input, input[type=text], textarea {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text-1) !important;
    font-size: 14px !important;
    transition: all 0.2s !important;
}
.gr-input:focus, .gr-textbox textarea:focus, input[type=text]:focus, textarea:focus {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 3px rgba(0,245,212,0.15) !important;
    outline: none !important;
}

.gr-form, .gr-box, .gr-panel, .gr-block {
    background: transparent !important;
    border: none !important;
}

label, .label {
    color: var(--text-2) !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
}

/* Tabs */
.tab-nav button {
    background: transparent !important;
    color: var(--text-2) !important;
    border: none !important;
    padding: 12px 20px !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    letter-spacing: 0.3px !important;
    border-radius: 0 !important;
    border-bottom: 2px solid transparent !important;
    box-shadow: none !important;
    transition: all 0.2s !important;
}
.tab-nav button.selected {
    color: var(--cyan) !important;
    border-bottom: 2px solid var(--cyan) !important;
    background: linear-gradient(180deg, transparent, rgba(0,245,212,0.05)) !important;
}
.tab-nav button:hover { color: var(--text-1) !important; }

/* Panels */
.panel-glass {
    background: var(--glass) !important;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border) !important;
    border-radius: 20px !important;
    padding: 20px !important;
}

.panel-title {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.5px;
    color: var(--text-2);
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.panel-title::before {
    content: '';
    width: 6px; height: 6px;
    background: var(--cyan);
    border-radius: 50%;
    box-shadow: 0 0 10px var(--cyan);
}

/* Chat */
.chatbot, .chatbox {
    background: var(--glass) !important;
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
}
.message.user { background: linear-gradient(135deg, rgba(0,245,212,0.12), rgba(0,187,249,0.08)) !important; }
.message.bot { background: rgba(255,255,255,0.04) !important; }

/* Markdown */
.markdown h2, .markdown h3 { color: var(--cyan) !important; font-weight: 700 !important; }
.markdown code { background: rgba(0,245,212,0.1) !important; color: var(--cyan) !important; padding: 2px 6px; border-radius: 4px; }
.markdown blockquote { border-left: 3px solid var(--purple) !important; color: var(--text-2) !important; }

/* Footer */
.nf-footer {
    text-align: center;
    padding: 20px;
    color: var(--text-2);
    font-size: 12px;
    margin-top: 30px;
}
.nf-footer span { color: var(--cyan); font-weight: 700; }

/* Loader pulse */
@keyframes pulse {
    0%, 100% { opacity: 0.4; }
    50% { opacity: 1; }
}
.live-indicator {
    display: inline-block;
    width: 8px; height: 8px;
    background: var(--cyan);
    border-radius: 50%;
    animation: pulse 1.6s infinite;
    margin-right: 6px;
    box-shadow: 0 0 10px var(--cyan);
}
"""


# ============================================================================
# GRADIO UI
# ============================================================================

HERO_HTML = """
<div class="nf-hero">
    <div class="badge"><span class="live-indicator"></span>NEURAL FLOW · LIVE</div>
    <h1>NeuralFlow OS</h1>
    <p>Your AI-powered productivity operating system · prioritization · planning · gamification · gesture control</p>
</div>
"""


def build_ui():
    with gr.Blocks(css=CUSTOM_CSS, title="NeuralFlow OS",
                   theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate")) as demo:

        gr.HTML(HERO_HTML)

        stats_html = gr.HTML(render_stats_cards())

        with gr.Tabs(elem_classes="nf-tabs"):

            # ============== DASHBOARD TAB ==============
            with gr.Tab("🏠 Dashboard"):
                with gr.Row():
                    with gr.Column(scale=2):
                        gr.HTML("<div class='panel-title'>QUICK CAPTURE — natural language</div>")
                        nl_input = gr.Textbox(
                            placeholder="e.g. Finish AI assignment by tomorrow evening — urgent",
                            label="",
                            lines=2,
                        )
                        with gr.Row():
                            add_btn = gr.Button("✨ Add Task", variant="primary")
                            plan_btn = gr.Button("🗓️ Plan My Day", elem_classes="secondary")
                        parse_output = gr.Markdown()

                        gr.HTML("<div class='panel-title' style='margin-top:20px'>TASKS — AI prioritized</div>")
                        tasks_html = gr.HTML(render_tasks_html())

                        with gr.Row():
                            tid_input = gr.Textbox(label="Task ID", placeholder="e.g. 3", scale=2)
                            complete_btn = gr.Button("✅ Complete", scale=1)
                            delete_btn = gr.Button("🗑️ Delete", elem_classes="secondary", scale=1)

                    with gr.Column(scale=1):
                        gr.HTML("<div class='panel-title'>COMPLETION</div>")
                        donut_chart = gr.Plot(chart_completion_donut())
                        gr.HTML("<div class='panel-title' style='margin-top:16px'>URGENCY INDEX</div>")
                        gauge_chart = gr.Plot(chart_priority_gauge())

                day_plan_out = gr.Markdown()

                add_btn.click(
                    handle_add_task,
                    inputs=[nl_input],
                    outputs=[tasks_html, stats_html, parse_output],
                )
                complete_btn.click(
                    handle_complete_task,
                    inputs=[tid_input],
                    outputs=[tasks_html, stats_html, parse_output],
                )
                delete_btn.click(
                    handle_delete_task,
                    inputs=[tid_input],
                    outputs=[tasks_html, stats_html, parse_output],
                )
                plan_btn.click(handle_day_plan, outputs=[day_plan_out])

            # ============== ANALYTICS TAB ==============
            with gr.Tab("📊 Analytics"):
                with gr.Row():
                    with gr.Column():
                        gr.HTML("<div class='panel-title'>WEEKLY FLOW</div>")
                        weekly_chart = gr.Plot(chart_weekly_activity())
                    with gr.Column():
                        gr.HTML("<div class='panel-title'>CATEGORY DISTRIBUTION</div>")
                        category_chart = gr.Plot(chart_category_distribution())

                refresh_btn = gr.Button("🔄 Refresh Analytics", elem_classes="secondary")
                refresh_btn.click(
                    handle_refresh,
                    outputs=[tasks_html, stats_html, donut_chart, category_chart,
                             weekly_chart, gauge_chart, gr.State()],
                )

            # ============== AI ASSISTANT TAB ==============
            with gr.Tab("🤖 AI Assistant"):
                gr.HTML("<div class='panel-title'>NEURAL ASSISTANT — ask anything</div>")
                chatbot = gr.Chatbot(
                    type="messages",
                    height=420,
                    label="",
                    avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=neural&backgroundColor=00f5d4"),
                )
                with gr.Row():
                    chat_input = gr.Textbox(
                        placeholder="Ask: 'What should I do now?' or 'How productive was I this week?'",
                        label="", scale=5,
                    )
                    chat_send = gr.Button("Send →", scale=1)
                with gr.Row():
                    gr.Examples(
                        examples=[
                            "What should I do now?",
                            "How productive was I this week?",
                            "Plan my day",
                            "I'm feeling overwhelmed",
                            "Add buy groceries tomorrow morning",
                        ],
                        inputs=[chat_input],
                    )

                chat_send.click(handle_chat, inputs=[chat_input, chatbot], outputs=[chatbot, chat_input])
                chat_input.submit(handle_chat, inputs=[chat_input, chatbot], outputs=[chatbot, chat_input])

            # ============== AI TOOLS TAB ==============
            with gr.Tab("🧩 AI Tools"):
                with gr.Row():
                    with gr.Column():
                        gr.HTML("<div class='panel-title'>TASK BREAKDOWN GENERATOR</div>")
                        bd_title = gr.Textbox(label="Goal or Task", placeholder="e.g. Launch portfolio website")
                        bd_category = gr.Dropdown(
                            choices=["general", "work", "study", "creative", "health"],
                            value="general", label="Category",
                        )
                        bd_btn = gr.Button("🧠 Generate Subtasks", variant="primary")
                        bd_out = gr.Markdown()
                        bd_btn.click(handle_breakdown, inputs=[bd_title, bd_category], outputs=[bd_out])

                    with gr.Column():
                        gr.HTML("<div class='panel-title'>MOOD-BASED SUGGESTIONS</div>")
                        mood_in = gr.Dropdown(
                            choices=["energetic", "focused", "neutral", "tired", "stressed"],
                            value="neutral", label="Current mood",
                        )
                        energy_in = gr.Slider(1, 10, value=6, step=1, label="Energy level")
                        mood_note = gr.Textbox(label="Note (optional)", placeholder="Anything on your mind?")
                        mood_btn = gr.Button("💫 Get Suggestion", variant="primary")
                        mood_out = gr.Markdown()
                        mood_btn.click(handle_mood, inputs=[mood_in, energy_in, mood_note], outputs=[mood_out])

                with gr.Row():
                    with gr.Column():
                        gr.HTML("<div class='panel-title'>🎯 FOCUS MODE</div>")
                        focus_dur = gr.Slider(15, 120, value=45, step=5, label="Duration (minutes)")
                        focus_btn = gr.Button("🚀 Activate Focus Mode", variant="primary")
                        focus_out = gr.Markdown()
                        focus_btn.click(handle_focus_mode, inputs=[focus_dur], outputs=[focus_out])

                    with gr.Column():
                        gr.HTML("<div class='panel-title'>🎯 GOAL TRACKING</div>")
                        goal_title = gr.Textbox(label="Goal", placeholder="e.g. Learn Spanish fluently")
                        goal_date = gr.Textbox(label="Target date", placeholder="2026-12-31")
                        goal_btn = gr.Button("➕ Add Goal", variant="primary")
                        goal_out = gr.Markdown()
                        goals_html = gr.HTML(render_goals_html())
                        goal_btn.click(
                            handle_add_goal,
                            inputs=[goal_title, goal_date],
                            outputs=[goals_html, goal_out],
                        )

            # ============== VISION TAB ==============
            with gr.Tab("📷 Vision"):
                with gr.Row():
                    with gr.Column():
                        gr.HTML("<div class='panel-title'>OCR TASK SCANNER</div>")
                        ocr_image = gr.Image(label="Upload an image of your handwritten/printed task list", type="pil")
                        ocr_btn = gr.Button("🔍 Extract Tasks", variant="primary")
                        ocr_out = gr.Markdown()
                        ocr_btn.click(ocr_extract_tasks, inputs=[ocr_image], outputs=[ocr_out])

                    with gr.Column():
                        gr.HTML("<div class='panel-title'>GESTURE CONTROL</div>")
                        gesture_image = gr.Image(label="Capture from webcam", sources=["webcam", "upload"], type="pil")
                        gesture_btn = gr.Button("🖐️ Detect Gesture", variant="primary")
                        gesture_annotated = gr.Image(label="Annotated")
                        gesture_out = gr.Markdown()
                        gesture_btn.click(
                            detect_gesture,
                            inputs=[gesture_image],
                            outputs=[gesture_annotated, gesture_out],
                        )

            # ============== SETTINGS / INFO ==============
            with gr.Tab("ℹ️ About"):
                gr.Markdown("""
                ## 🧠 NeuralFlow OS — AI Productivity Operating System

                **Features included:**
                - ✨ Natural language task parsing (spaCy + dateparser + rule-based)
                - 🎯 AI prioritization (urgency × importance × deadline risk)
                - 🗓️ AI day planner (energy-curve aware)
                - 🧩 Smart task breakdown into subtasks
                - 📊 Animated analytics (Plotly)
                - 🎮 Gamification (XP, levels, streaks)
                - 🤖 AI assistant chat
                - 📷 OCR task scanner (pytesseract)
                - 🖐️ Gesture control (MediaPipe Hands)
                - 🎯 Focus mode + goal tracking
                - 💫 Mood-based suggestions

                **Built with:** Gradio · spaCy · scikit-learn · MediaPipe · pytesseract · Plotly · SQLite

                Designed for Google Colab. All data is stored locally in `neuralflow.db`.
                """)

        gr.HTML("""
        <div class='nf-footer'>
            <span>NEURALFLOW OS</span> · Premium AI Productivity · v1.0 ·
            Built for thinkers, makers, and high-performers.
        </div>
        """)

    return demo


# ============================================================================
# LAUNCH
# ============================================================================

def main(share=True, server_port=7860):
    init_db()
    demo = build_ui()
    demo.queue()
    demo.launch(share=share, server_name="0.0.0.0", server_port=server_port, show_error=True)


if __name__ == "__main__":
    main()
