"""
Workout Plan Generator — single-page application using Python, Streamlit and LLM ( Used Groq for this use case.)

Collects structured inputs about user's fitness goals, calls Groq to generate a personalized workout plan.

Run:
    export GROQ_API_KEY="your-key"
    streamlit run workout-plan-generator.py
    Access the app with this URL : http://localhost:8501/
"""

from __future__ import annotations

import os
import re
from typing import Literal

import streamlit as st
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError

FitnessGoal = Literal[
    "Build muscle",
    "Lose fat",
    "General fitness",
    "Improve endurance",
]
ExperienceLevel = Literal["Beginner", "Intermediate", "Advanced"]
EquipmentAccess = Literal["No equipment", "Home dumbbells", "Full gym"]

FITNESS_GOALS: list[FitnessGoal] = [
    "Build muscle",
    "Lose fat",
    "General fitness",
    "Improve endurance",
]
EXPERIENCE_LEVELS: list[ExperienceLevel] = ["Beginner", "Intermediate", "Advanced"]
EQUIPMENT_OPTIONS: list[EquipmentAccess] = [
    "No equipment",
    "Home dumbbells",
    "Full gym",
]

DEFAULT_MODEL = "openai/gpt-oss-20b"

st.set_page_config(
    page_title="Workout Plan Generator",
    page_icon="🏋️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 960px; }
      div[data-testid="stForm"] {
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1rem 1.25rem 0.5rem;
      }
      [data-testid="stMetricValue"] {
        font-size: 20px;
      }
      .plan-output {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Backend functions -----------

def build_prompt(
    fitness_goal: FitnessGoal,
    experience_level: ExperienceLevel,
    days_per_week: int,
    equipment_access: EquipmentAccess,
    injuries_or_limitations: str | None = None,
) -> tuple[str, str]:
    """Build system and user prompts that enforce constraints and structured output."""
    limitations = (injuries_or_limitations or "").strip()
    has_injury_input = bool(limitations)

    system_prompt = """You are an experienced strength and conditioning coach writing practical workout plans.

Rules you must follow:
1. Respect every constraint in the user message — equipment access, training days per week, experience level, and injuries/limitations.
2. Never prescribe exercises that require equipment the user does not have.
3. If the user reports injuries or limitations, choose safer alternatives.
4. Do not diagnose conditions or make medical claims. Do not promise cures or guaranteed outcomes.
5. If injury-related input was provided, end the plan with a short disclaimer telling the user to consult a qualified professional before starting.
6. Output ONLY the workout plan in the exact format below — no preamble, no closing commentary beyond the disclaimer when required.

Required output format (use Markdown):

## Weekly overview
- 2–4 bullet points summarizing the split and focus.

## Day 1 — [Session name]
**Warm-up:** 2–3 bullet points
**Workout:**
| Exercise | Sets | Reps | Rest |
|----------|------|------|------|
| ... | ... | ... | ... |
**Cool-down:** 1–2 bullet points

Repeat the same Day block for each training day (Day 1 through Day N where N equals days per week).
For remaining days in the week, add:

## Rest days
- List which days are rest/active recovery and what to do.

## Progression tips
- 2–3 bullets on how to progress over 4 weeks."""

    user_prompt = f"""Create a one-week workout plan with these inputs:

- Fitness goal: {fitness_goal}
- Experience level: {experience_level}
- Training days per week: {days_per_week}
- Equipment access: {equipment_access}
- Injuries or limitations: {limitations if has_injury_input else "None reported"}

Hard requirements:
- Plan exactly {days_per_week} training day(s), not more and not fewer.
- Every exercise must be doable with: {equipment_access}.
- Match difficulty to: {experience_level}.
- Align volume and exercise selection with the goal: {fitness_goal}.
- Keep each session roughly 45–60 minutes unless the user is a beginner with only 1 day/week (then up to 75 minutes is OK).
- Use clear exercise names. Include sets, reps, and rest for each exercise."""

    if has_injury_input:
        user_prompt += (
            f"\n- Treat these limitations as mandatory filters: {limitations}"
            "\n- Include the injury disclaimer at the end."
        )

    return system_prompt, user_prompt


def validate_inputs(
    fitness_goal: str,
    experience_level: str,
    days_per_week: int,
    equipment_access: str,
) -> tuple[bool, str]:
    """Return (is_valid, error_message)."""
    if fitness_goal not in FITNESS_GOALS:
        return False, "Please choose a valid fitness goal from the dropdown."
    if experience_level not in EXPERIENCE_LEVELS:
        return False, "Please choose a valid experience level from the dropdown."
    if equipment_access not in EQUIPMENT_OPTIONS:
        return False, "Please choose a valid equipment option."
    if days_per_week < 1 or days_per_week > 7:
        return False, "Days per week must be between 1 and 7."
    return True, ""


def _looks_like_structured_plan(text: str, expected_days: int) -> bool:
    """Check that the model returned a day-by-day plan, not a wall of text."""
    if not text or len(text.strip()) < 200:
        return False
    day_headers = re.findall(r"^##\s*Day\s+\d+", text, flags=re.MULTILINE | re.IGNORECASE)
    if len(day_headers) >= expected_days:
        return True
    alt_headers = re.findall(r"^Day\s+\d+\s*[—\-:]", text, flags=re.MULTILINE | re.IGNORECASE)
    return len(alt_headers) >= expected_days


def generate_workout_plan(
    fitness_goal: FitnessGoal,
    experience_level: ExperienceLevel,
    days_per_week: int,
    equipment_access: EquipmentAccess,
    injuries_or_limitations: str | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """
    Build a prompt from structured inputs, call the Groq API, and return the plan text.

    Raises:
        ValueError: Invalid inputs or malformed/empty model response.
        RuntimeError: Missing API key or API/network failures.
    """
    is_valid, error_message = validate_inputs(
        fitness_goal, experience_level, days_per_week, equipment_access
    )
    if not is_valid:
        raise ValueError(error_message)

    key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not key:
        raise RuntimeError("No Groq API key found. Set the GROQ_API_KEY environment variable ")

    system_prompt, user_prompt = build_prompt(
        fitness_goal,
        experience_level,
        days_per_week,
        equipment_access,
        injuries_or_limitations,
    )

    try:
        client = Groq(api_key=key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_tokens=2500,
        )
    except AuthenticationError as exc:
        raise RuntimeError(
            "Authentication failed — check that your Groq API key is correct."
        ) from exc
    except RateLimitError as exc:
        raise RuntimeError(
            "Groq rate limit reached. Wait a moment and try again."
        ) from exc
    except APIConnectionError as exc:
        raise RuntimeError(
            "Could not reach Groq. Check your internet connection and try again."
        ) from exc
    except APIStatusError as exc:
        raise RuntimeError(
            f"Groq returned an error (HTTP {exc.status_code}). Please try again later."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Unexpected error while calling Groq: {exc}"
        ) from exc

    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as exc:
        raise RuntimeError("Groq returned an unexpected response shape.") from exc

    if not content or not content.strip():
        raise ValueError(
            "The model returned an empty response. Please try generating again."
        )

    plan_text = content.strip()
    if not _looks_like_structured_plan(plan_text, days_per_week):
        raise ValueError(
            "The model response did not look like a complete day-by-day plan. "
            "Please try generating again."
        )

    return plan_text


# --- UI Implementation ---

st.title("Workout Plan Generator")
st.caption(
    "Enter your training details, then generate a personalized weekly plan powered by Groq."
)

with st.sidebar:
    st.header("API setup")
    st.markdown(
        "Set `GROQ_API_KEY` in your environment, or paste a key here. "
        "The sidebar value overrides the environment variable."
    )
    api_key_input = st.text_input(
        "Groq API key",
        type="password",
        placeholder="gsk_...",
        help="Get a free key at console.groq.com",
    )

with st.form("workout_inputs"):
    col1, col2 = st.columns(2)
    with col1:
        fitness_goal = st.selectbox("Fitness goal", FITNESS_GOALS)
        experience_level = st.selectbox("Experience level", EXPERIENCE_LEVELS)
    with col2:
        days_per_week = st.slider(
            "Days available per week",
            min_value=1,
            max_value=7,
            value=3,
        )
        equipment_access = st.selectbox("Equipment access", EQUIPMENT_OPTIONS)

    injuries_or_limitations = st.text_area(
        "Injuries or limitations (Optional)",
        placeholder='e.g. "bad knees", "no overhead pressing"',
        height=80,
    )

    submitted = st.form_submit_button("Generate Plan", type="primary", use_container_width=True)

if submitted:
    st.session_state.pop("plan_error", None)

    is_valid, validation_error = validate_inputs(
        fitness_goal,
        experience_level,
        days_per_week,
        equipment_access,
    )
    if not is_valid:
        st.error(validation_error)
    else:
        with st.spinner("Building your plan…"):
            try:
                plan = generate_workout_plan(
                    fitness_goal=fitness_goal,
                    experience_level=experience_level,
                    days_per_week=days_per_week,
                    equipment_access=equipment_access,
                    injuries_or_limitations=injuries_or_limitations,
                    api_key=api_key_input or None,
                )
                st.session_state["plan"] = plan
                st.session_state["plan_inputs"] = {
                    "fitness_goal": fitness_goal,
                    "experience_level": experience_level,
                    "days_per_week": days_per_week,
                    "equipment_access": equipment_access,
                    "injuries_or_limitations": injuries_or_limitations.strip(),
                }
            except ValueError as exc:
                st.session_state.pop("plan", None)
                st.error(str(exc))
            except RuntimeError as exc:
                st.session_state.pop("plan", None)
                st.error(str(exc))

if "plan" not in st.session_state:
    st.info("Fill in the form above and click **Generate Plan** to see your weekly breakdown.")
    st.stop()

inputs = st.session_state["plan_inputs"]
plan = st.session_state["plan"]

st.divider()
st.subheader("Your weekly plan")
summary_cols = st.columns(4)
summary_cols[0].metric("Goal", inputs["fitness_goal"])
summary_cols[1].metric("Level", inputs["experience_level"])
summary_cols[2].metric("Days / week", inputs["days_per_week"])
summary_cols[3].metric("Equipment", inputs["equipment_access"])

if inputs["injuries_or_limitations"]:
    st.warning(
        "You noted injuries or limitations — treat this plan as general guidance only, "
        "not medical advice. Stop any movement that causes pain."
    )

st.markdown('<div class="plan-output">', unsafe_allow_html=True)
st.markdown(plan)
st.markdown("</div>", unsafe_allow_html=True)
