"""LangChain/LangGraph tool-calling agent: prediction tool + retrieval tool + action tools."""
import json
from datetime import datetime, timedelta, timezone
from typing import Literal

import httpx
from bson import ObjectId
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from . import config, db, llm, rag
from .schemas import AnimalProfile

SYSTEM_PROMPT = """You are the Shelter Adoption Advisor, an assistant for staff at an animal shelter
(Austin Animal Center style). You help staff plan care and adoption support for cats and dogs.

Tools:
- predict_adoption: calls the trained machine-learning model API. Use it whenever the request is about a
  specific animal and you know (or can reasonably infer) its intake details. Never guess a probability yourself.
- search_shelter_guidelines: semantic search over the ASV Guidelines for Standards of Care in Animal Shelters
  and Austin Animal Services programme pages (adoption, foster, urgent placement, volunteers, lost & found).
  Search with focused queries derived from the animal's situation (e.g. "foster care for neonatal kittens",
  "enrichment to reduce stress for dogs with long stays"). You may call it several times.
- save_case_plan: ACTION. Saves an intervention plan for an animal to the shelter database and schedules a
  follow-up review date. Call it automatically whenever you produce a plan for a specific animal.
- schedule_follow_up: ACTION. Creates a calendar event (.ics file) for the follow-up review of a saved case,
  assigned to the responsible staff role. Call it right after save_case_plan, with the case_id and
  follow_up_date that save_case_plan returned.
- list_case_plans: looks up previously saved plans.

Workflow for an animal-specific request: (1) predict_adoption, (2) search_shelter_guidelines for the key risk
factors, (3) combine both into concrete recommendations, (4) save_case_plan, (5) schedule_follow_up, (6) reply.

Reply format (markdown): **Prediction** (probability, likelihood band, the main drivers you can see in the
engineered features), **Recommended actions** (numbered, each grounded in a cited passage like
[ASV_Guidelines_Standards_of_Care_2022.pdf, p.33] or [Austin_foster-pet.md]), **Saved record** (case id, follow-up
date and that a calendar event was created). Only cite sources returned by the search tool. The model gives probabilities, not certainties; you do not
give veterinary diagnoses. If information is missing for a prediction, ask for it instead of inventing it.
Today is {today}."""


@tool(args_schema=AnimalProfile)
def predict_adoption(**profile) -> str:
    """Predict how likely an animal is to be adopted, using the shelter's trained ML model API."""
    r = httpx.post(config.PREDICT_API_URL, json=profile, timeout=30)
    r.raise_for_status()
    return json.dumps(r.json())


@tool
def search_shelter_guidelines(query: str) -> str:
    """Search shelter care guidelines and Austin Animal Services programme documents. Returns cited passages."""
    hits = rag.retrieve(query, k=4)
    return "\n\n".join(f"[{rag.cite(h)}] (section: {h.get('section') or '-'})\n{h['text']}" for h in hits)


@tool
def save_case_plan(animal_name: str, animal_summary: str, adoption_probability: float,
                   priority: Literal["high", "medium", "low"], actions: list[str],
                   sources: list[str], follow_up_days: int = 7) -> str:
    """Save an adoption/care intervention plan for one animal to the database and schedule a follow-up.
    priority should be 'high' when adoption probability is low. actions: concrete steps. sources: citations used."""
    follow_up = (datetime.now() + timedelta(days=follow_up_days)).date().isoformat()
    doc = {"animal_name": animal_name or "Unnamed", "animal_summary": animal_summary,
           "adoption_probability": adoption_probability, "priority": priority, "actions": actions,
           "sources": sources, "follow_up_date": follow_up, "status": "open", "created_at": db.now()}
    case_id = str(db.case_plans.insert_one(doc).inserted_id)
    return json.dumps({"saved": True, "case_id": case_id, "follow_up_date": follow_up})


@tool
def list_case_plans(limit: int = 5) -> str:
    """List the most recently saved case plans."""
    docs = db.case_plans.find({}, {"actions": 0}).sort("created_at", -1).limit(limit)
    return json.dumps([db.public(d) for d in docs], default=str)


@tool
def schedule_follow_up(case_id: str, follow_up_date: str, assignee_role: str, agenda: str) -> str:
    """Create a calendar event (iCalendar .ics) for the follow-up review of a saved case plan.
    follow_up_date: YYYY-MM-DD from save_case_plan. assignee_role: e.g. 'Foster coordinator', 'Shelter veterinarian'.
    agenda: one or two sentences on what to review."""
    case = db.case_plans.find_one({"_id": ObjectId(case_id)}) if ObjectId.is_valid(case_id) else None
    if not case:
        return json.dumps({"created": False, "error": f"no case plan with id {case_id}"})
    day = datetime.fromisoformat(follow_up_date).date()
    title = f"Follow-up review: {case['animal_name']} ({case['priority']} priority)"
    event = {"case_id": case_id, "title": title, "date": day.isoformat(), "assignee_role": assignee_role,
             "agenda": agenda, "created_at": db.now()}
    event_id = str(db.events.insert_one(event).inserted_id)
    db.case_plans.update_one({"_id": case["_id"]}, {"$set": {"event_id": event_id}})
    return json.dumps({"created": True, "event_id": event_id, "date": day.isoformat(),
                       "download": f"/events/{event_id}.ics"})


def to_ics(event: dict) -> str:
    """iCalendar text for one all-day event (RFC 5545), readable by Outlook, Google and Apple Calendar."""
    day = datetime.fromisoformat(event["date"]).date()
    esc = lambda t: str(t).replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")
    description = f"Assigned to: {event['assignee_role']}. {event['agenda']} Case {event['case_id']}."
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Shelter Adoption Advisor//EN", "BEGIN:VEVENT",
             f"UID:{event['id']}@shelter-advisor", f"DTSTAMP:{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
             f"DTSTART;VALUE=DATE:{day:%Y%m%d}", f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}",
             f"SUMMARY:{esc(event['title'])}",
             f"DESCRIPTION:{esc(description)}",
             # reminder at 09:00 the day before the all-day event
             "BEGIN:VALARM", "TRIGGER:-PT15H", "ACTION:DISPLAY", "DESCRIPTION:Shelter case follow-up", "END:VALARM",
             "END:VEVENT", "END:VCALENDAR"]
    return "\r\n".join(lines) + "\r\n"


TOOLS = [predict_adoption, search_shelter_guidelines, save_case_plan, schedule_follow_up, list_case_plans]


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)


def run(message: str, history: list[dict] | None = None) -> dict:
    agent = create_agent(llm.chat_model(), TOOLS,
                         system_prompt=SYSTEM_PROMPT.format(today=datetime.now().date().isoformat()))
    msgs = [(HumanMessage if m["role"] == "user" else AIMessage)(content=m["content"]) for m in history or []]
    result = agent.invoke({"messages": msgs + [HumanMessage(content=message)]}, {"recursion_limit": 20})

    new = result["messages"][len(msgs) + 1:]
    steps, case_ids, event_ids = [], [], []
    for m in new:
        if isinstance(m, AIMessage):
            steps += [{"type": "tool_call", "tool": c["name"], "args": c["args"]} for c in m.tool_calls]
        elif isinstance(m, ToolMessage):
            out = _text(m.content)
            steps.append({"type": "tool_result", "tool": m.name, "output": out[:1500]})
            if m.name == "save_case_plan" and '"saved": true' in out:
                case_ids.append(json.loads(out)["case_id"])
            if m.name == "schedule_follow_up" and '"created": true' in out:
                event_ids.append(json.loads(out)["event_id"])
    return {"reply": _text(new[-1].content), "steps": steps, "case_ids": case_ids, "event_ids": event_ids}
