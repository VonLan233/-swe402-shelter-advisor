# Shelter Adoption Advisor

SWE402 Data Mining · Lan Yichen · SWE2309518

The advisor helps shelter staff decide which new arrivals need extra support. For an individual cat or dog, it calls the adoption prediction API, searches professional guidelines and Austin programme pages, and saves a cited care plan and a follow-up calendar event in MongoDB. The model estimates direct adoption during a shelter stay. A transfer or a return to an owner also counts as a non-adoption.

## Public Docker images

| Service | Docker Hub | Image |
|---|---|---|
| Next.js frontend | [Frontend repository](https://hub.docker.com/r/vonlan233/shelter-advisor-frontend) | `vonlan233/shelter-advisor-frontend:latest` |
| FastAPI backend | [Backend repository](https://hub.docker.com/r/vonlan233/shelter-advisor-backend) | `vonlan233/shelter-advisor-backend:latest` |
| MongoDB Atlas Local | [Database repository](https://hub.docker.com/r/mongodb/mongodb-atlas-local) | `mongodb/mongodb-atlas-local:8.0` |

Both application images support Linux amd64 and arm64. The backend image includes the trained model and seven source documents. Running the app does not require training or a Python installation on the host.

## Quick start

Use Docker Desktop or Docker Engine with Compose v2, an internet connection and a [Google Gemini API key](https://aistudio.google.com/apikey) with access to the configured embedding and chat models. API usage is subject to the account's quota and billing settings.

1. Extract the ZIP and open a terminal inside `shelter-advisor/`, next to `docker-compose.yml`.
2. Copy `.env.example` to `.env` if you do not already have one. On macOS or Linux, use `cp -n .env.example .env`. Replace the `GOOGLE_API_KEY` placeholder in the copy. Keep `DOCKERHUB_USER=vonlan233` to use the published images. Keep the file private.
3. Pull the published images and start all three containers with one command.

```bash
docker compose up -d --pull always --no-build
```

Open the [web app](http://localhost:3000), [API documentation](http://localhost:8000/docs) and [health check](http://localhost:8000/health). The prediction service starts first. On a fresh database the backend embeds 420 passages and creates a cosine-similarity vector index. This can take several minutes. Wait for `"rag_ready": true` before using the advisor or document search. The database retains the embeddings across restarts.

- Check service state with `docker compose ps`. If indexing fails, check `rag_error` at `/health`, the key, model access and quota. After changing `.env`, run `docker compose up -d --force-recreate backend`. To retry with unchanged settings, run `docker compose restart backend`.
- To stop without losing the cases or index, run `docker compose down`. For local development, build the application from the Dockerfiles with `docker compose up -d --build --pull never` after pulling the database image.
- For optional DeepSeek chat, set `LLM_PROVIDER=deepseek` and `DEEPSEEK_API_KEY`. Gemini is still required for embeddings. The recorded demonstration uses Gemini.
- Compose binds ports 3000, 8000 and 27017 to loopback. This classroom application has no login. Use sample profiles and avoid sensitive information. Requests are logged locally, and model prompts and document text are sent to the configured hosted services.

## Try the workflow

1. On **Advisor**, keep the default unnamed stray dog. Change **Condition** to **Injured** and **Age** to **8 years**. Click **Check adoption likelihood**.
2. Click **Build care plan with advisor**. Expand **How the advisor got here** to see the prediction, document queries, retrieved text, saved case ID and calendar event.
3. Open **Saved plans & history** and download **Calendar file**. The appointment references the case ID. The application does not send invitations.
4. In **Ask the guidelines**, ask “What does someone need to adopt a pet in Austin?” Compare the answer's numbered references with the retrieved excerpts.

The recorded run returned 10.41% for this dog, shown as 10% on the intake card. The web form uses the server clock for month, weekday and hour. Scores can change with time, and the LLM can choose different queries or actions. The example below fixes the date and time for a reproducible prediction.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/predict` | Score one intake profile using the tuned random forest |
| POST | `/ask` | Answer a question with numbered citations and ranked passages |
| POST | `/agent` | Return the advisor's reply, tool trace, case IDs and event IDs |
| GET | `/cases`, `/events`, `/events/{id}.ics` | Read plans, review events and download an iCalendar file |
| GET | `/history` | Read logged requests and responses |
| GET | `/metadata`, `/health` | Check model metrics, input options and indexing status |

### Prediction request

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "animal_type":"Dog", "intake_type":"Stray", "intake_condition":"Normal",
  "sex_upon_intake":"Intact Male", "age_upon_intake":"3 years", "breed":"Pit Bull Mix",
  "color":"Brown/White", "name":"", "prior_intakes":0, "intake_datetime":"2024-12-05T06:00:00"
}'
```

### Prediction response

```json
{
  "adoption_probability": 0.3596,
  "likelihood": "low",
  "predicted_outcome": "Not adopted",
  "engineered_features": {
    "animal_type": "Dog",
    "intake_type": "Stray",
    "intake_condition": "Normal",
    "sex": "Male",
    "sterilized": "Intact",
    "breed_primary": "Pit Bull",
    "color_primary": "Brown",
    "age_days": 1095.75,
    "is_mix": 1,
    "multicolor": 1,
    "has_name": 0,
    "prior_intakes": 0,
    "intake_month": 12,
    "intake_dow": 3,
    "intake_hour": 6
  },
  "model": "RandomForestClassifier (tuned with GridSearchCV)"
}
```

## Reproduce Tasks 2a and 2b

The ZIP includes `data/intakes.csv`, `data/outcomes.csv`, the notebook with its outputs and the fitted model in `backend/app/model/`. The two data files are the snapshots used for the report. Fresh downloads may differ.

Use a working copy because Step 37 writes a new model and metadata there. Keep Docker Compose running for the two real HTTP prediction checks in Steps 39 and 40. Both checks compare the served probability with the local model. Run these commands from the extracted project root with Python 3.13.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt matplotlib seaborn mlxtend scipy requests ipykernel nbconvert
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --inplace notebook/SWE402_Assignment.ipynb
```

The 40 code cells include data integration, cleaning, correlation analysis, Apriori rules, four classifiers and an 18-setting grid search with three folds. The held-out ROC-AUC was 0.8166. The split is by stay, so the same animal can appear in training and test data.

## Reproduce the RAG evaluation

The [eight questions, original answers and 40 ranked sources](eval/rag_eval_results.md) are included for inspection without API calls. To run a fresh evaluation, wait for the index and activate the environment above. The script calls the application for answers and uses a separate hosted chat call to score grounding. In a POSIX shell, export the variables from your own trusted `.env` for the judge.

```bash
set -a
. ./.env
set +a
python eval/rag_eval.py http://127.0.0.1:8000
```

New results go to `eval/rag_eval_latest.md`. Missing judge scores are marked N/A and excluded from the mean. Check the reported coverage. Hit@5 and MRR match filenames, so inspect the passages as well. The original run missed the kitten fee after short-line filtering and refused the Cactus Cats question despite retrieving the source.

## Source map

| Path | Contents |
|---|---|
| `notebook/SWE402_Assignment.ipynb` | Data mining, model training, evaluation and API checks |
| `backend/app/features.py`, `predictor.py` | Shared feature engineering and inference |
| `backend/app/rag.py`, `llm.py` | Document processing, Gemini embeddings, MongoDB vector search and cited answers |
| `backend/app/agent.py` | LangChain agent with prediction, retrieval, database and calendar tools |
| `backend/app/main.py`, `db.py` | FastAPI routes and MongoDB collections |
| `frontend/app/` | Next.js interface and server-side proxy |
| `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` | Container builds and deployment |

## Data sources

- City of Austin Open Data Portal, [Austin Animal Center Intakes](https://data.austintexas.gov/d/wter-evkm) and [Outcomes](https://data.austintexas.gov/d/9t4d-g238).
- Association of Shelter Veterinarians, [Guidelines for Standards of Care in Animal Shelters](https://doi.org/10.56771/ASVguidelines.2022), second edition, 2022, CC BY 4.0.
- Six Austin Animal Services programme pages. The first line of each Markdown file in `backend/knowledge_base/` gives its source URL.
