from datetime import datetime, timezone

from pymongo import MongoClient

from . import config

client = MongoClient(config.MONGO_URI, serverSelectionTimeoutMS=5000, tz_aware=True)
db = client[config.MONGO_DB]
requests_log = db["requests"]      # every user request + model/agent response
case_plans = db["case_plans"]      # records created by the agent's action tool
chunks = db["chunks"]              # RAG knowledge base (text + embedding)
events = db["events"]              # follow-up calendar events created by the agent


def now():
    return datetime.now(timezone.utc)


def log_request(kind: str, payload: dict, response: dict) -> str:
    return str(requests_log.insert_one({"kind": kind, "request": payload, "response": response,
                                        "created_at": now()}).inserted_id)


def public(doc: dict) -> dict:
    """Mongo doc -> JSON-friendly dict."""
    doc = dict(doc)
    doc["id"] = str(doc.pop("_id"))
    return doc
