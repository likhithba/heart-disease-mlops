# Revision summary

**Original:** `reports/final_report.pdf` (10 pages). Left untouched.
**Revised:** `final_submission/final_report_revised.pdf` (**exactly 10 pages**, A4), plus an editable `.docx` and the Markdown source.

## 1. What did not change

Project title, student details, course information, repository URL, dataset choice, every model result, the MLflow experiment, the CI/CD, Docker, Kubernetes and monitoring implementations, all 14 embedded screenshots, both architecture diagrams, the EDA and evaluation figures, and the appendix commands. No code or architecture was changed for the report. No new experiments, runs, screenshots or metrics were created.

## 2. Corrections

Full detail with evidence is in `technical_corrections.md`. The most important:

1. **Logistic Regression grid.** It is now explained correctly why the code uses `l1_ratio` ∈ {0, 1}: scikit-learn 1.9.1 deprecates `penalty`. The review brief's suggestion to describe this differently was **not** applied, because it contradicts the code and the library documentation (verified empirically).
2. **Probability versus confidence.** Defined, with the calibration caveat, in the report (Section 8) and the README.
3. **Pearson correlation on nominal codes.** The limitation is explained; the disease-rate plots are presented as the better evidence.
4. **Test versus CV.** The explanation of why test scores exceed CV scores (sampling variability of 61 patients) is reworded so the test set is no longer implied to be the better estimate.
5. **MLflow.** Per-run-type logging is stated precisely; candidate runs log parameters and metrics only.
6. **Reproducibility.** What was actually tested (repeat runs, a quick-mode clean environment, the Windows retrain) and its limits (Linux-specific lock file, cross-platform floating-point differences).
7. **Kubernetes.** The NodePort → LoadBalancer sequence is explained, so the text matches the screenshots. The environment is stated as a local Docker Desktop cluster.
8. **Monitoring.** Unevidenced items (the Kubernetes scrape target, the lower dashboard panels) are labelled as configured but not captured, and the 7.5% versus 9.7% error rate is explained.
9. **Evidence matching.** The build-environment uvicorn check is no longer cited as Docker evidence. Run #6 is described at job level, matching its screenshot.
10. **Facts tightened.** "1988 data" → "collected before 1988". The dataset choice is now justified with actual missing-value counts per site.

## 3. Academic writing changes

* **Abstract** rewritten to cover the problem, data, models, selection rule, key results, technologies, outcome and educational limitation, without implementation detail.
* **Introduction** now motivates MLOps (reproducibility, traceability, train/serve consistency, automated testing, observability) and separates the *model* from the *application*.
* **Interpretation added after every results block:** what tuning actually changed for each model; why identical accuracy hides different false-negative counts; why models within one fold standard deviation are not clearly ranked; the reasoning behind the 7.5% error rate.
* **Explanations of purpose** for scaling, one-hot encoding, the in-pipeline preprocessing, cross-validation, tuning, the two-stage Docker build, Docker versus Kubernetes, each probe type, resource requests and limits, and what Prometheus collects versus what Grafana shows.
* **Selection policy** presented as an explicit three-part rule (primary, tolerance, secondary), with the recall rationale and no clinical claim.
* **Discussion** rewritten around three engineering observations instead of repeating numbers. **Conclusion** states what was demonstrated and learned, without production-readiness claims.
* **Limitations** retained in full (all six), written as one compact paragraph.
* **Repetition** of the same results across the abstract, discussion and conclusion was removed.

## 4. Presentation changes

* Figures numbered 1–15 and tables 1–4, with captions; every figure is referenced in the text.
* In-text citations [1]–[12] added; references converted to a consistent IEEE style; Prometheus and Grafana separated; scikit-learn User Guide, Docker, GitHub Actions and the Kubernetes probes page added. Every URL was opened during review.
* Images keep their original aspect ratio (fixed width, automatic height); no screenshot was cropped except Figure 8, which shows only the top half of the original screenshot (the part with the `kubectl get svc` output). The full screenshot is unchanged in `screenshots/`.
* Paired figures share a caption with (a)/(b) labels; page numbers appear in the footer; tables use a shaded header row.
* Body text is 10.1 pt, the same as the original report. To fit 10 pages, a few screenshots were reduced in width; all were checked for legibility at print resolution. Type size and margins were not reduced.

## 5. Facts removed during tightening

To stay within 10 pages without shrinking the type, these details from the original were removed or generalised. None is needed to support a claim, and each is still documented in the repository:

| Removed or generalised | Still available in |
|---|---|
| Exact MLflow store paths (`sqlite:///mlflow.db`, `./mlartifacts`) in Section 7 (the `mlflow ui` command is still in the appendix) | `src/tracking/mlflow_tracking.py`, README |
| "tree and XGBoost internals" as the example of skops-trusted types | `technical_corrections.md`, code |
| `predict.py` "checks for required features, enforces training column order" | `src/models/predict.py`, tests |
| Validation "failing loudly on violations" (now "validates … against its documented domain") | `src/data/preprocessing.py` |
| Build-environment uvicorn check (`prediction 1, probability 0.9977`), intentionally removed as non-container evidence | `screenshots/evidence/local_api_demo.txt` |
| ConfigMap keys `LOG_LEVEL`, `MODEL_PATH`; RuntimeDefault seccomp profile | `deployment/kubernetes/*.yaml` |
| How Minikube (`minikube tunnel`) or a cloud provider would provide the load balancer | README, `docs/VIVA_QA.md` Q29 |
| The sentence with the `kubectl apply` / `rollout status` commands in Section 11 (commands are in the appendix) | Appendix, README |
| Exact Prometheus metric names (e.g. `api_requests_total`); now described by what they measure | README "Monitoring", `src/api/metrics.py` |
| Grouping of non-API routes under the `unmatched` label | `src/api/main.py`, `docs/VIVA_QA.md` |
| "No header row" for the raw file | `data/README.md` |
| The label "(optional model)" for XGBoost | — |

## 6. Files

| File | Purpose |
|---|---|
| `final_report_revised.pdf` | Submission version, 10 pages |
| `final_report_revised.docx` | Editable Word version, same content. Validated; 9 pages in LibreOffice, so pagination in Word may differ slightly |
| `final_report_revised.md` | Complete Markdown source (image paths relative to this folder) |
| `report_style.css` | Stylesheet used to render the PDF from the Markdown |
| `technical_corrections.md` | Each correction: original issue, corrected text, reason, verification |
| `verification_checklist.md` | Claims still needing your confirmation, verified claims, assignment coverage |
| `revision_summary.md` | This file |

To regenerate the PDF from the Markdown (from inside `final_submission/`): `pandoc final_report_revised.md -f markdown+link_attributes+fenced_divs+implicit_figures -t html5 --standalone --css report_style.css --embed-resources -o report.html`, then print `report.html` to PDF from Chrome (A4, no headers or footers).
