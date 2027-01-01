# 1. Introduction

The Shelter Adoption Advisor is a web application for intake staff at an animal shelter. Staff enter what they know when a cat or dog arrives. An AI agent then estimates the chance of adoption, looks up shelter care guidelines and saves a care plan with a follow-up date.

## 1.1 Problem statement

Many public shelters work close to capacity. Each extra day in a kennel costs space, staff time and money, and it adds to the animal's stress and disease risk. Staff decide from experience which animals need a foster home, medical care or a featured listing, and that decision often comes after an animal has already waited for weeks. Written guidance exists, but it is long. The guidelines of the Association of Shelter Veterinarians (ASV, 2022) run to 84 pages, and busy intake staff rarely have time to consult them.

## 1.2 Objectives

Table: Project objectives and results | 8,52,40
| ID | Objective | Result |
|---|---|---|
| O1 | Classify whether a stay will end in adoption from intake information only, with a ROC-AUC of at least 0.80. | Met. The test ROC-AUC was 0.817. |
| O2 | Answer staff questions only from the document collection and cite the sources. | Seven of eight answers had valid citation numbers. See Section 6.1. |
| O3 | Build an agent that chains prediction, retrieval and a database action without step-by-step instructions. | Met in the case study and video. See Section 5. |
| O4 | Deliver a containerised application with public images on Docker Hub. | Met. One command starts all three containers. |

## 1.3 Practical value

Animals with a low predicted chance of adoption can be flagged on the day they arrive, so support can start earlier. Recommendations cite a professional standard or a local programme, which lets staff check the advice. Saved plans and follow-up dates also give managers a record to review. In this dataset, the Austin Animal Center took in about 14,000 cats and dogs a year.

# 2. Data sources

## 2.1 Structured dataset

The data comes from the City of Austin Open Data Portal (City of Austin, 2025a, 2025b). It records every animal that entered and left the Austin Animal Center.

Table: Structured dataset used for data mining | 22,78
| Item | Description |
|---|---|
| Source | Austin Animal Center Intakes (wter-evkm) and Outcomes (9t4d-g238), public domain |
| Size | 173,812 intake rows and 173,775 outcome rows, October 2013 to May 2025, 12 columns each |
| Key columns | Animal ID, date and time, intake type, condition, animal type, sex, age, breed, colour, name and outcome type |
| Modelling table | 162,136 cat and dog stays, each intake linked to its next outcome |
| Target | adopted = 1 if the stay ends in adoption (50.9%), otherwise 0 |

The dataset suits this problem because it contains real operational records with a clear binary target. The columns match what an intake clerk writes down, so the model can score a new arrival without information from the future. For example, the model uses sex upon intake because shelters often sterilise animals before adoption.

## 2.2 Document collection

The ASV guidelines are an openly licensed professional standard. The Austin pages come from the same organisation as the dataset, so a recommendation such as foster placement refers to a programme that exists. Together they cover what good care requires and what this shelter can offer.

Table: Documents in the knowledge base | 40,26,34
| Document | Publisher | Use |
|---|---|---|
| Guidelines for Standards of Care in Animal Shelters, 2nd ed., 84 pages | ASV (2022), CC BY 4.0 | Medical care, enrichment, foster care and capacity |
| Six web pages on adoption, fostering, volunteering, placement and lost pets | City of Austin Animal Services (2026) | Local programmes, fees, adopter rules and placement options |

# 3. Data mining findings and model results

## 3.1 Data preparation

Table: Data quality issues and treatment | 42,58
| Issue found | Treatment |
|---|---|
| 36 duplicate intake rows and 26 duplicate outcome rows | Removed. |
| Two date formats, some with time zones | Converted to one local date and time format. |
| Separate intake and outcome files, with repeated stays | Linked to the next recorded outcome for that animal with merge_asof. This left 56 extra rows sharing an animal and outcome time. |
| 1,622 intakes without an outcome and 46 outcomes without a type | Removed because they have no label. |
| Wildlife, livestock, birds and euthanasia requests | Removed because adoption is not the expected outcome. |
| 10 negative ages in the raw file, 9 after filtering | Converted to days. For modelling, missing ages used the training median for the same animal type. |
| 22,118 stays above the IQR limit of 4.7 years | Kept to represent older pets. No age exceeded the 25-year cap. |
| Missing names (29% of intakes) and one missing sex | Names became a has_name flag. The missing sex became Unknown. |

Feature engineering produced 15 features. They include age in days, sex, sterilisation status, primary breed and colour, has_name, previous stays, and the month, weekday and hour of intake. Columns known only after the outcome were dropped. After an 80/20 split, categories with fewer than 200 training records were grouped as Other. One-hot encoding gave 122 columns. StandardScaler was fitted on the numeric attributes of the training set only.

## 3.2 Exploratory findings

Figure: Adoption rate by intake type, condition, sterilisation status and name | figures/rates.png | 17.4

Age and intake type showed clear differences. Animals of 3–6 months were adopted about 65% of the time, compared with 31% for animals over seven years. Owner surrenders (67%) and abandoned animals (65%) were mostly adopted. Only 18% of Public Assist intakes were, and 64% of them returned to their owners. Animals with a name were adopted in 58% of stays, compared with 32% of those without one. Health and sex at intake also mattered. Adoption rates were 54% for animals in normal condition, 36% for injured, 31% for sick and 25% for aged animals. Most animals of unknown sex were young kittens. Only 0.45% of this group were adopted directly, while 83% were transferred to partner organisations. Intakes peaked in May and June.

The correlation analysis linked has_name and Owner Surrender with adoption. Age, unknown sex and Public Assist intake had negative correlations. Apriori (Agrawal & Srikant, 1994) was then used with a minimum support of 0.03 and a minimum confidence of 0.6 to find combinations of attributes linked to each outcome.

Table: Selected association rules | 62,20,18
| Rule | Confidence | Lift |
|---|---|---|
| Age under 3 months, normal condition, named → Adopted | 0.80 | 1.57 |
| Public Assist, dog → Not adopted | 0.85 | 1.72 |
| Sterilised status unknown → Not adopted | 0.996 | 2.03 |

## 3.3 Predictive modelling

Four classifiers from the course were trained with scikit-learn (Pedregosa et al., 2011). They were compared with 3-fold cross-validation on 129,708 training stays, so the test set stayed untouched.

Table: Cross-validation results for four classifiers | 34,14,14,12,12,14
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.687 | 0.678 | 0.735 | 0.705 | 0.752 |
| Decision Tree (depth 12) | 0.724 | 0.687 | 0.843 | 0.757 | 0.786 |
| Random Forest (100 trees) | 0.732 | 0.701 | 0.826 | 0.758 | 0.806 |
| KNN (k = 15) | 0.689 | 0.668 | 0.776 | 0.718 | 0.749 |

The Random Forest had the best accuracy, F1 and ROC-AUC. Both tree-based models beat Logistic Regression, which suggests that the relationships are not linear. Age is one example: adoption is low for newborns, high for young animals and lower again for seniors.

GridSearchCV was then used to tune the Random Forest. It tried 18 combinations of tree count, maximum depth and minimum leaf size. The best used 200 trees, a depth of 25 and a leaf size of 1, with a cross-validated ROC-AUC of 0.812.

Table: Results on the held-out test set of 32,428 stays | 34,14,14,12,12,14
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest, default | 0.737 | 0.728 | 0.773 | 0.749 | 0.814 |
| Random Forest, tuned | 0.739 | 0.709 | 0.829 | 0.764 | 0.817 |

Figure: Confusion matrix and ROC curve of the tuned Random Forest | figures/confusion_roc.png | 15

Tuning raised recall from 0.773 to 0.829 at the cost of some precision. Accuracy and ROC-AUC changed little. Age (0.17) and has_name (0.10) had the highest feature importance. This measure favours numeric attributes with many values, so it was read together with the findings in Section 3.2.

The final model is saved with joblib together with the scaler, column list, category lists and median ages. FastAPI serves it at POST /predict. In the notebook, an unnamed three-year-old stray pit bull mix scored 0.36 (low). A named three-month-old kitten surrendered by its owner scored 0.63 (moderate).

## 3.4 How the agent uses the prediction

The system prompt instructs the agent to obtain the probability from the model. Its predict_adoption tool calls the model API, and the result guides the later steps.

Table: From model output to agent decision | 28,72
| Model output | How the agent uses it |
|---|---|
| Likelihood band | The API returns low (below 0.40), moderate (0.40 to below 0.65) or high. The tool description recommends high priority for animals in the low band. The LLM sets the priority in the saved plan. |
| Engineered features | Age, condition and sterilisation status help the agent write search queries, such as medical care for injured shelter animals. |
| Probability | The value is shown to staff and stored in the case plan. |

The intake time defaults to server time when staff leave it unspecified. The model uses the month, weekday and hour. The two API examples use a fixed time to make their probabilities reproducible.

# 4. System architecture and design

## 4.1 Components and request flow

Figure: Containers, agent tools and external services in the application | figures/architecture.png | 14.6

The browser sends application requests to Next.js, which forwards /api calls to FastAPI. For an agent request, the LLM decides which tool to call. The agent calls /predict over HTTP, searches MongoDB through the RAG pipeline and writes the plan to MongoDB. The reply includes a trace of its tool calls. Requests to the prediction, question and agent endpoints are logged.

## 4.2 Main design decisions

Table: Design decisions and reasons | 40,60
| Decision | Reason |
|---|---|
| One features.py for training and serving | New animals are prepared in the same way as the training data. The notebook checks that both outputs are identical. |
| MongoDB Atlas Local for records and vectors | One database container stores plans, logs and embeddings. No separate vector database is needed. |
| Prediction tool uses HTTP | The agent and the web page use the same model API, and each call is logged. |
| LangChain create_agent with typed tools | Pydantic checks the tool arguments before a tool runs. |
| Provider set by an environment variable | The LLM provider is a configuration setting, with options for Gemini and DeepSeek. The submitted system runs on Gemini. |
| Server-side proxy in the frontend | The browser needs only one address, and the same image runs on any host. |
| Knowledge base built in the background | Prediction works at once. The /health endpoint reports when document search is ready. |
| Secrets kept in .env | The file is excluded from the source code, and .env.example lists the variables. |
| Multi-platform images | Docker Hub holds amd64 and arm64 versions of both images. |

## 4.3 Retrieval pipeline

The pipeline first cleans the documents by filtering running headers, page numbers and short menu lines. Hyphenated words are joined, and the chapter name is kept as metadata. The text is then split into sentence-aware chunks of about 180 words that overlap by two sentences. The collection gives 420 chunks: 384 from the ASV guidelines and 36 from the Austin pages. The gemini-embedding-001 model turns each chunk into a 768-dimension vector. MongoDB $vectorSearch compares the vectors by cosine similarity and returns the top five passages for a question. Gemini 3.5 Flash-Lite then answers from the numbered passages only. The response lists each file, its similarity score and the PDF page where applicable. The agent retrieves four passages per query and can run multiple searches.

# 5. Application results

## 5.1 Building a care plan

The screenshots show a run with the published images and an initially empty database. The case was an unnamed eight-year-old injured stray dog.

Figure: Intake card with the prediction (left) and the agent's reply (right) | figures/ui_advisor.png | 15.2

The model returned a probability of 0.107, which falls in the low band, and the intake card shows it as 11%. Each of the four recommended actions in the reply cites pages from the ASV guidelines. The two labels under the reply confirm the saved case and link to the calendar file. The tool calls behind this reply are listed below.

Table: Tool calls made for the injured dog | 8,34,58
| Step | Tool | Input or result |
|---|---|---|
| 1 | predict_adoption | Returned 0.1071, low, Not adopted. |
| 2 | search_shelter_guidelines | Searched for injured dog care and medical treatment. |
| 3 | search_shelter_guidelines | Searched for stress reduction and enrichment for a senior dog. |
| 4 | save_case_plan | Saved four actions with a follow-up in seven days. |
| 5 | schedule_follow_up | Created an event for 2 January 2027, assigned to the shelter veterinarian and foster coordinator. |

## 5.2 Reviewing saved plans

Figure: The saved case plan with its priority, cited actions and follow-up date | figures/ui_records.png | 17.6

The plan was saved with high priority, as expected for a low likelihood. Staff can download the follow-up as an .ics file and import it into a calendar application.

## 5.3 Asking the guidelines

Figure: A cited answer and the passages retrieved from the ASV guidelines | figures/ui_guidelines.png | 15.5

The question was how often staff must observe shelter animals. The answer, at least once every 24 hours, cites passage 3 on page 38. Cited passages have a blue border, and every passage shows its similarity score.

# 6. Critical evaluation

## 6.1 Retrieval and answer quality

For eight POST /ask questions, Hit@5 and mean reciprocal rank (MRR) track the first expected filename in the top five. Keyword measures substring matches. Cited checks that the answer uses valid passage numbers. A second call to the same LLM rates support from 1 to 5.

Table: RAG evaluation on eight test questions | 6,38,10,10,12,10,14
| ID | Question topic | Hit@5 | MRR | Keyword | Cited | Grounded |
|---|---|---|---|---|---|---|
| 1 | Adoption fees for senior dogs and kittens | 1 | 1.0 | 0.5 | 1 | 5 |
| 2 | Requirements to adopt a pet in Austin | 1 | 1.0 | 1.0 | 1 | 5 |
| 3 | Care of neonatal kittens | 1 | 1.0 | 1.0 | 1 | 5 |
| 4 | How often animals must be observed | 1 | 1.0 | 1.0 | 1 | 5 |
| 5 | Enrichment for dogs on long stays | 1 | 1.0 | 0.5 | 1 | 5 |
| 6 | What the Cactus Cats program is | 1 | 1.0 | 0.0 | 0 | 1 |
| 7 | What to do after finding a lost dog | 1 | 1.0 | 1.0 | 1 | 5 |
| 8 | Capacity for care | 1 | 1.0 | 1.0 | 1 | 5 |
| | **Mean** | **1.00** | **1.00** | **0.75** | **0.88** | **4.5** |

An expected file ranked first for all eight questions. Seven answers used valid citations and received the full support score. In Q6, the system retrieved the correct Cactus Cats passages but declined to answer. The eight answers and 40 ranked sources are recorded in eval/rag_eval_results.md.

## 6.2 Strengths

The main strength is that staff can check the advice. Predictions come from a model trained on real stays, and recommendations carry a file name and, for the PDF, a page number. Staff can also open the tool trace to see the inputs and results behind a plan. The application is useful on the first day of a stay because the model uses only information available at intake.

## 6.3 Limitations

The first limitation is the scope of the prediction. Test accuracy was 74% using intake information alone. Temperament, photographs and adopter demand are not part of an intake record, so the score is a prompt for staff review. A low score does not always mean a bad outcome either, because the not adopted class includes a return to the owner or a rescue transfer as well as euthanasia. The data also affects how the results should be read. Some animals enter the shelter more than once. Of 32,428 test stays, 5,369 involve an animal also seen in training, so a split by animal would give a stricter estimate. In the historical data, bully-breed dogs were adopted less often than other dogs (46% and 52%). The agent is told to raise the priority of animals with low scores so that they receive more support. Finally, the programme documents describe one shelter, and the agent was tested on a few cases from that setting. Another shelter would add its own pages to the knowledge base.

## 6.4 Risks and mitigation

Table: Risks, current controls and next steps | 22,42,36
| Risk | Current control | Next step |
|---|---|---|
| Inaccurate LLM responses | Answers must use and cite retrieved passages. Sources and scores are shown. | Check wording against the source. In Q4, “should” became “must” for six-month exams. |
| Invented probability | The prompt forbids guessing, and the trace shows the tool result. | Compare the reply with the tool output in code. |
| Unwanted action | Actions only create an internal record and a calendar file. | Ask staff to confirm a plan before it is saved. |
| Prompt injection in documents | The document folder is curated. | Screen files if uploads are added. |
| Use as veterinary advice | The prompt forbids diagnosis. | Route medical cases to a veterinarian. |
| Hosted API failure or limits | Failed calls are retried. Prediction works without the LLM. | Add a second provider as a fallback. |

## 6.5 Future improvements

The next version of the model would group stays by animal, hold out later arrivals and fit preprocessing in each fold. Probability calibration and errors across breed and colour groups would also be checked. For retrieval, short lines such as the $100 kitten fee in Q1 should be retained before the index is rebuilt. Staff could then check the relevance of each cited passage and flag changes in policy wording. The agent should ask staff to confirm a plan before saving it, and the priority could be set in code from the likelihood band. Sign-in and role permissions would be added before use in a real shelter.

# 7. Conclusion

The Shelter Adoption Advisor turns an intake record into a care plan. A Random Forest trained on Austin Animal Center data reached a test ROC-AUC of 0.817. The agent passes intake details to that model, searches the guidelines and saves a plan with a follow-up event. The model met the ROC-AUC objective of 0.80, and the expected document ranked first for all eight test questions. The application helps staff decide which animals to review first and gives them cited guidance for each plan. Staff make the final decision about care.

# 8. Submission links

The source code, notebook, Docker images and demonstration video are available at the links in Table 13. The demonstration video uses the published images and the same 420 indexed passages. Its case differs from the one in Section 5. Both dogs are eight-year-old injured strays. Figure 4 shows a neutered black Labrador Retriever mix (10.71%). The video shows an intact brown and white Pit Bull mix (10.41%, displayed as 10%). Several inputs differ, so the score difference cannot be attributed to a single feature. In the video the agent ran two searches, saved four actions at high priority and scheduled a review for 7 January 2027.

Table: Links to the submitted work | 26,74
| Item | Link |
|---|---|
| Source code | https://github.com/VonLan233/-swe402-shelter-advisor |
| Notebook with outputs | https://github.com/VonLan233/-swe402-shelter-advisor/blob/main/notebook/SWE402_Assignment.ipynb |
| Backend image | https://hub.docker.com/r/vonlan233/shelter-advisor-backend |
| Frontend image | https://hub.docker.com/r/vonlan233/shelter-advisor-frontend |
| Demonstration video | https://drive.google.com/file/d/1NEKaM8k0NAacxBBTUhwKAhc7SyBAXx92/view?usp=sharing |

# References

Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules. In *Proceedings of the 20th International Conference on Very Large Data Bases* (pp. 487–499).

Association of Shelter Veterinarians. (2022). *The Association of Shelter Veterinarians' guidelines for standards of care in animal shelters* (2nd ed.). https://doi.org/10.56771/ASVguidelines.2022

City of Austin. (2025a). *Austin Animal Center intakes* [Data set]. https://data.austintexas.gov/d/wter-evkm

City of Austin. (2025b). *Austin Animal Center outcomes* [Data set]. https://data.austintexas.gov/d/9t4d-g238

City of Austin Animal Services. (2026). *Adopt a pet*. https://www.austintexas.gov/services/adopt-pet

City of Austin Animal Services. (2026). *Cactus Cats*. https://www.austintexas.gov/animal-services/cactus-cats

City of Austin Animal Services. (2026). *Foster a pet*. https://www.austintexas.gov/services/foster-pet

City of Austin Animal Services. (2026). *Lost and found pets*. https://www.austintexas.gov/animal-services/lost-and-found-pets

City of Austin Animal Services. (2026). *Urgent and rescue placement*. https://www.austintexas.gov/animal-services/urgent-and-rescue-placement

City of Austin Animal Services. (2026). *Volunteer*. https://www.austintexas.gov/animal-services/volunteer

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
