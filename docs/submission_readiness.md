# Submission Readiness

Status snapshot: 2026-12-06.

## Completed repository-side work

- Path A implementation is present: trained Random Forest classifier, runtime feature contract,
  recorded-video inference, live WebRTC page, Streamlit user flow, exports, and privacy boundary.
- Current automated verification: 67 tests passed, Ruff clean, and bytecode compilation passed.
- Local Streamlit startup was verified through the server health endpoint.
- Mendeley dataset audit, model metadata, calibration metadata, internal metrics, evaluation
  figures, sample run outputs, and exported report/deck artifacts are available in the workspace.
- The report and slide sources explicitly distinguish internal processed-feature metrics from
  real online-class video performance.

## Manual acceptance gates still requiring the group

1. Run the main page in a browser and analyze a consented representative video.
2. Open **Live Camera**, grant camera permission, start and stop WebRTC, and verify overlays,
   metrics, and optional recording.
3. **Reported complete:** Repeat setup and a short demo on each group member's laptop.
4. If external claims are required, collect consented online-class footage, annotate it, and keep
   participant/session-separated validation data separate from training and calibration data.
5. **Complete:** The official `Rubrics_SoftwareCategory.md` is now present and reconciled with the
   attached project statement. Its 5-mark Streamlit Community Cloud item remains unverified.
6. Create the final single ZIP and submit it through the course-required channel.

## Rubric alignment snapshot

This is a readiness audit, not a predicted mark allocation.

| Rubric area | Current evidence | Remaining risk |
|---|---|---|
| Problem definition | Report identifies users, need, inputs, outputs, objectives, and ethical scope. | Explain the use case consistently during viva. |
| Dataset and preprocessing | Audited Mendeley V3 data, feature contract, leakage-aware split, imputation, and limitations. | No participant/session grouping is available in the public data. |
| Algorithm understanding | Candidate comparison, Random Forest rationale, parameters, pipeline, and viva guide. | Each member should rehearse the explanation. |
| Model implementation | Saved model, runtime adapter, inference path, and actual probability predictions. | External camera-domain parity remains unvalidated. |
| Model evaluation | Validation/test metrics, confusion matrix, ROC/PR, feature importance, and model comparison figures. | Metrics are processed-feature results, not labelled classroom-video results. |
| Streamlit application | Local recorded-video and live-camera flows, exports, errors, and local multi-laptop success reported. | Community Cloud deployment is not verified; rubric assigns 5 marks to it. |
| Testing and reliability | 67 automated tests, Ruff, compileall, local app smoke test, and group-reported laptop checks. | Representative labelled online-class test data remains open. |
| Report, code, presentation | Markdown sources plus exported PDF/DOCX report, PDF deck, and submission ZIP. | Final upload and presentation delivery remain external actions. |
| Demonstration and viva | Working offline/live paths and viva/live-modification guide. | Classroom demonstration and live modification rehearsal remain to be performed. |

## Evidence boundary

The current repository proves code-level behavior, local pipeline execution, and the group-reported
multi-laptop check. It does not prove public cloud deployment or accuracy on independently labeled
online-class video.
