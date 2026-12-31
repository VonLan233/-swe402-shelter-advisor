"""All settings come from environment variables; no secrets live in the code."""
import os

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
MONGO_DB = os.getenv("MONGO_DB", "shelter_advisor")

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")          # Gemini chat + embeddings
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")      # optional alternative chat model
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()  # gemini | deepseek
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

# the agent's prediction tool calls the model through its HTTP API
PREDICT_API_URL = os.getenv("PREDICT_API_URL", "http://localhost:8000/predict")
KNOWLEDGE_DIR = os.getenv("KNOWLEDGE_DIR", os.path.join(os.path.dirname(__file__), "..", "knowledge_base"))
