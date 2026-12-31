import logging
import threading
from contextlib import asynccontextmanager

from bson import ObjectId
from fastapi import FastAPI, HTTPException, Response

from . import agent, db, predictor, rag
from .schemas import AgentRequest, AnimalProfile, AskRequest, Prediction

logging.basicConfig(level=logging.INFO)
state = {"rag_ready": False, "rag_error": None}


def _ingest():
    try:
        n = rag.ingest()
        state.update(rag_ready=True, chunks=n)
    except Exception as e:  # keep the API up (prediction still works) and report it on /health
        logging.exception("RAG ingestion failed")
        state["rag_error"] = str(e)


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=_ingest, daemon=True).start()
    yield


app = FastAPI(title="Shelter Adoption Advisor API", version="1.0", lifespan=lifespan,
              description="Adoption-likelihood model, RAG over shelter guidelines, and an AI agent that combines them.")


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", **state}


@app.get("/metadata", tags=["prediction"], summary="Model info and valid input options")
def metadata():
    return predictor.metadata()


@app.post("/predict", response_model=Prediction, tags=["prediction"], summary="Predict adoption likelihood")
def predict(profile: AnimalProfile):
    result = predictor.predict(profile.model_dump())
    db.log_request("predict", profile.model_dump(), result)
    return result


@app.post("/ask", tags=["rag"], summary="Answer a question from the shelter documents, with citations")
def ask(req: AskRequest):
    if not state["rag_ready"]:
        raise HTTPException(503, f"knowledge base not ready: {state['rag_error'] or 'indexing in progress'}")
    result = rag.answer(req.question, req.k)
    db.log_request("ask", req.model_dump(), result)
    return result


@app.post("/agent", tags=["agent"], summary="Send a request to the AI agent")
def run_agent(req: AgentRequest):
    result = agent.run(req.message, [t.model_dump() for t in req.history])
    result["request_id"] = db.log_request("agent", req.model_dump(), result)
    return result


@app.get("/history", tags=["records"], summary="Recent requests and responses")
def history(limit: int = 20, kind: str | None = None):
    q = {"kind": kind} if kind else {}
    return [db.public(d) for d in db.requests_log.find(q).sort("created_at", -1).limit(limit)]


@app.get("/cases", tags=["records"], summary="Case plans saved by the agent")
def cases(limit: int = 50):
    return [db.public(d) for d in db.case_plans.find().sort("created_at", -1).limit(limit)]


@app.get("/events", tags=["records"], summary="Follow-up calendar events created by the agent")
def events(limit: int = 50):
    return [db.public(d) for d in db.events.find().sort("created_at", -1).limit(limit)]


@app.get("/events/{event_id}.ics", tags=["records"], summary="Download a follow-up event as an iCalendar file")
def event_ics(event_id: str):
    doc = db.events.find_one({"_id": ObjectId(event_id)}) if ObjectId.is_valid(event_id) else None
    if not doc:
        raise HTTPException(404, "event not found")
    return Response(agent.to_ics(db.public(doc)), media_type="text/calendar",
                    headers={"Content-Disposition": f'attachment; filename="follow-up-{event_id}.ics"'})
