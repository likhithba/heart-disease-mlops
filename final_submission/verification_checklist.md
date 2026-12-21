# Verification checklist

Status of every implementation claim in the revised report.

* **✅ Verified:** checked during review against code, committed outputs, logs or screenshots.
* **⚠️ Needs your confirmation:** cannot be verified from the available files; listed with the action needed.

## A. Claims that still need your manual verification

| # | Item | Why it is open | What to do |
|---|---|---|---|
| 1 | **Latest commit not on GitHub.** The repository on GitHub is at `9f6f683`. Your local commit with the LoadBalancer/CI-failure report update, and the README "Response fields" edit made in this review, are not pushed. | Seen by cloning the public repository. | `git add . ; git commit -m "docs: revised report and README API notes" ; git push`, then check the Actions tab. |
| 2 | **CI status of later pushes.** Only run #1 (success) and run #6 (deliberate failure) are evidenced. The outcomes of the other runs on `main` were not seen. | GitHub Actions API access was not available in the review session; only screenshots were used. | Open the Actions tab and confirm the most recent run on `main` is green. The report claims only runs #1 and #6, so nothing in it changes either way. |
| 3 | **Reference bibliographic details** for [2] (Detrano et al., *Am. J. Cardiol.*, vol. 64, no. 5, pp. 304–310, 1989) and [5] (Chen & Guestrin, *Proc. 22nd ACM SIGKDD*, 2016, pp. 785–794). | Volume, issue and page numbers are standard citations, but they could not be opened against the publisher pages in the review environment. All URLs and the UCI citation were checked. | Confirm in Google Scholar or your library database, 1 minute each. |
| 4 | **Prometheus scraping the Kubernetes deployment.** The `heart-api-k8s` job is configured, but no screenshot shows it UP. | The report already says "configured … not captured separately". | Optional: with Kubernetes and Compose both running, screenshot Prometheus → Status → Target health. |
| 5 | **Grafana prediction panels** (outcomes, class mix, mean probability). | Defined in the dashboard but below the captured area. The report states this. | Optional: scroll down and screenshot the lower half of the dashboard. |
| 6 | **Docker "(healthy)" status.** Health is evidenced by the container log (Docker's `HEALTHCHECK` calling `/ready`), not by a `docker ps` screenshot showing `(healthy)`. | The `docker compose ps` screenshot was taken while the status was "health: starting". | Optional: `docker run ...`, wait 30 s, `docker ps`, screenshot. |
| 7 | **Per-type MLflow run counts on your PC.** The 3/3/76/1 split was confirmed by querying the build-environment store, which uses identical code. Your UI shows 83 runs in total (screenshot `05`). | Your local `mlflow.db` was not queried. | Optional: in the MLflow UI, filter by `tags.stage` to confirm. |
| 8 | **Demo video.** Required by the assignment PDF ("short video recording of the overall pipeline"). | Not part of the report; not yet produced. | Record it using `docs/VIDEO_SCRIPT.md`. |
| 9 | **DOCX pagination in Microsoft Word.** The PDF is exactly 10 pages. The DOCX rendered as 9 pages in LibreOffice (with Cambria substituted); Word may paginate slightly differently. | Different layout engines. | Submit the PDF as the 10-page report. Use the DOCX only if an editable version is required. |
| 10 | **Student details and title page** (name, BITS ID, email, repository URL). | Copied unchanged from the original. | Final read-through. |
| 11 | **Course policy on AI assistance.** | Outside the scope of a technical review. | Check your course rules and disclose if required. |

## B. Claims verified during review

| Area | Claim in revised report | Evidence |
|---|---|---|
| Dataset | UCI id 45, Janosi et al. 1989, DOI 10.24432/C52P4X, CC BY 4.0, donated 1988 | UCI dataset page; `data/raw/download_manifest.json` |
| Dataset | 303 rows; 6 missing (ca 4, thal 2); other sites 782/698/273 missing; 139 positive / 164 negative | Raw files; preprocessing log; screenshot `01` |
| EDA | All correlations, disease rates, outliers and the 68% male share | Executed notebook outputs |
| Preprocessing | Median/most-frequent imputation, scaling, one-hot (`drop="if_binary"`, `handle_unknown="ignore"`), inside `Pipeline` | `src/features/build_features.py`; `tests/test_preprocessing.py` |
| Split | Stratified 80/20, 242/61, seed 42 | `src/config.py`; `model_metadata.json` |
| Grids | LR 16, RF 36, XGB 24 candidates; LR penalty via `l1_ratio` | `src/models/train.py`; scikit-learn 1.9.1 docs; empirical check |
| Selection rule | CV ROC-AUC, 0.01 tolerance, CV recall; used as `GridSearchCV` refit | `select_best()`, `refit_auc_then_recall()`; unit tests |
| Results | Every value in Table 3; TN 27 / FP 6 / FN 1 / TP 27 | `reports/model_comparison.csv`; `artifacts/model_metadata.json` |
| Reproducibility | Identical repeat runs (build environment); clean-environment run; Windows run matches except XGB CV | Training logs; `clean_env_reproducibility.log`; Windows CSV |
| MLflow | 83 runs = 3 + 3 + 76 + 1; per-type logging; model registered v1 | Tracking store query; screenshots `03`, `05`, `06` |
| Packaging | joblib pipeline 5 KB; metadata fields; probability/confidence definitions | `artifacts/`; `src/models/predict.py` |
| Tests | 36 tests pass; ruff clean | `pytest` output; screenshot `07` |
| CI | 3 jobs and steps; run #1 success (2 min 28 s, 3 artifacts); run #6 failure | Workflow YAML; screenshots `16`, `16c` |
| Docker | Two-stage, slim base, UID 10001, HEALTHCHECK `/ready`, single worker; CI and local smoke tests | `Dockerfile`; screenshots `08`–`11c` |
| Kubernetes | Docker Desktop Kubernetes, kubeadm v1.36.1, single node; 2/2 running; probes and resources; NodePort then LoadBalancer | Manifests; screenshots `12`–`13c`; `evidence/k8s_loadbalancer_smoke_test.txt` |
| Monitoring | JSON logs without bodies; metrics; synthetic load 2 × 300 (271/29); Prometheus rates; Grafana values | `src/api/main.py`; screenshots `11c`, `14`, `15`, `15b` |

## C. Assignment coverage (assignment PDF and FAQ)

| Requirement | Report section | Status |
|---|---|---|
| Data acquisition script/instructions, cleaning, EDA (histograms, heatmap, class balance, missing values, feature relationships) | 2, 3, Appendix | ✅ |
| Scaling/encoding, ≥ 2 models, tuning documented, CV, accuracy/precision/recall/F1/ROC-AUC | 4, 5, 6 | ✅ |
| MLflow parameters, metrics, artifacts, plots, model versions | 7 | ✅ (candidate runs log parameters and metrics only; stated) |
| Reusable model format, requirements, preprocessing pipeline | 8 | ✅ |
| Unit tests; GitHub Actions with lint, tests, training; artifacts and logs; fails on errors | 9 | ✅ |
| Docker + FastAPI, `/predict` JSON with prediction + confidence, runs locally | 8, 10 | ✅ |
| Kubernetes manifests, Load Balancer/Ingress, verified endpoints, screenshots | 11 | ✅ (local cluster; stated) |
| Request logging, Prometheus + Grafana | 12 | ✅ |
| Report: setup instructions, EDA and modelling, tracking summary, architecture, CI/CD and deployment screenshots, repository link | All, Appendix | ✅ |
| 10-page report as PDF | — | ✅ exactly 10 pages |
| Access instructions for local testing | Appendix | ✅ |
| Short video | — | ⚠️ pending (item A8) |
