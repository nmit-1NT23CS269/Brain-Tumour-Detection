# NeuroScan AI — Project Handoff for AI Agents

This document summarizes the implementation visible in this repository. Treat source code and current artifacts as authoritative if they differ from this overview. This is an educational/research project, **not a clinically validated diagnostic system**.

## Project summary for a reviewer

**Project goal:** provide a single web workspace that can screen a 2D brain MRI image into four broad classes and help patients and clinicians discuss the result. It aims to bring image upload, AI output, visual explanation, patient history, clinician review, reports, and general educational Q&A into one workflow.

**Important result:** the checked-in evaluation report records **24.81% accuracy on 1,600 balanced test images**. With four equally represented classes, random guessing would be about 25%; this recorded result is therefore not useful evidence of reliable scanning. The report also records **0% recall for Normal and Pituitary**, meaning none of the examples in those two classes were correctly identified in that evaluation. This score may not correspond to current weights because the artifact has no model version/date, and trained weights are absent from this checkout.

An individual result's **confidence** (for example, 82%) is the model's score for that image; it is not the model's measured accuracy and does not mean there is an 82% chance of a correct diagnosis.

### Main feature promises and what the repository delivers

| Intended promise | What is implemented | Current fulfillment |
|---|---|---|
| Classify MRI scans into Glioma, Meningioma, Pituitary, or Normal | Transfer-learning training/inference code, four-class probabilities, result UI | **Code implemented; scan inference unavailable here** because trained weights are missing. Recorded accuracy is 24.81%, so dependable classification is not demonstrated. |
| Make the result easier to review | Confidence, per-class scores, quality checks, Grad-CAM, region overlay, warnings | **Partly implemented.** Grad-CAM and overlays are illustrative; the fallback segmentation is heuristic and neither is clinically validated. |
| Keep scans and care history together | SQLite schema, scan history, patient dashboard, PDF reports, clinical notes | **Workflow implemented in code.** The SQLite database is local runtime data and is not included in this checkout. |
| Connect patients with clinicians | Role-based patient/doctor/admin screens, doctor verification, invitation/consent flows, appointments | **Workflow implemented in code.** Real email/SMS delivery and production operations require configuration/integration. |
| Explain the app and answer general questions | Mastishka knowledge retrieval, optional LLM providers and web search | **Implemented as an informational assistant.** Online providers are optional; answers are not medical advice. |
| Demonstrate model quality | Training Hub, metrics, confusion matrix, ROC plot, model-comparison code | **Reporting implemented, results not satisfactory.** The available evaluation is weak and model selection currently needs a more rigorous holdout process. |

## 1. What the project does

NeuroScan AI is a Python/Streamlit web application for uploading a 2D brain MRI image, classifying it into one of four categories, displaying confidence and supporting visualizations, saving scan history, and producing reports. It also has patient, doctor, and administrator workspaces; consent-based patient/doctor relationships; and an optional medical-information assistant.

**Main stack:** Python 3.10/3.11, Streamlit, TensorFlow/Keras, OpenCV, NumPy, scikit-learn, SQLite, Plotly/Matplotlib, and ReportLab. Pinned dependencies are in `requirements.txt`; run locally with `python -m streamlit run app.py`.

## 2. Scan workflow and main algorithm

The main UI is `app.py`; scan orchestration is in `backend/scan_service.py`.

1. The upload UI accepts JPG/JPEG/PNG up to 10 MB. On the patient upload page, the file is re-encoded for image inspection (removing EXIF from that inspection copy), dimensions/contrast/color are checked, and `preprocessing/ood_guard.py` checks for MRI-like image properties before inference.
2. `preprocessing/image_processing.py` converts to RGB, resizes to **224 × 224**, creates float32 pixels in `[0, 1]`, adds a batch dimension, and estimates sharpness/contrast quality. The scan service also retains the original upload bytes for the saved record.
3. `model/cnn_model.py` loads `models/exports/best_model.keras`, applies the model-family-specific Keras preprocessing function, predicts class probabilities, and optionally generates Grad-CAM.
4. The predicted class, probability distribution, confidence/uncertainty, quality, heatmap focus summary, and optional segmentation are assembled into a result.
5. The app persists the result and image bytes to SQLite, shows it in the UI/history, and can create a downloadable PDF.

### Classifier

The primary algorithm is **CNN transfer learning**, not a hand-written rule-based classifier. The model registry (`models/model_registry.py`) supports ImageNet-pretrained **VGG16, ResNet50, EfficientNetB0, and MobileNetV2** backbones. Each model has a classification head: global average pooling → Dense(512, ReLU) → batch normalization → dropout(0.40) → Dense(256, ReLU) → dropout(0.25) → four-unit softmax.

Training (`models/training.py`) trains the head with the pretrained base frozen, then fine-tunes the top layers at a lower learning rate while freezing batch-normalization layers. It uses class weights, categorical cross-entropy with label smoothing, augmentation, checkpoints, early stopping, and learning-rate reduction. It evaluates all four backbones on the test generator and chooses the model with the highest **F1 score**; the selected model is copied to `best_model.keras`. Exact active backbone/version should be read from `model_metadata.json`, not assumed from the supported list.

The four output categories are **Glioma, Meningioma, Normal, Pituitary**. The highest calibrated probability supplies the displayed predicted class.

### Confidence and uncertainty

`model/calibrate.py` fits scalar temperature scaling on a validation split and records expected calibration error (ECE). At inference, model probabilities are converted to pseudo-logits and temperature-scaled; if no calibration file exists, temperature defaults to `1.0`. The default low-confidence threshold is **0.70**. The result is marked uncertain if its confidence is below the threshold **or** the top-two probability gap is below **0.15**. Confidence is a model score, not the same thing as measured accuracy or a clinical probability.

### Grad-CAM and region highlighting

- **Grad-CAM** (`explainability/gradcam.py`) uses gradients for the selected class at a final convolutional layer, then overlays a heatmap on the image. It indicates model attention, not a tumor boundary; the code explicitly says the visualization is not clinically validated.
- **Segmentation/highlight** (`segmentation/tumor_segmentation.py`) uses an exported U-Net if available. Otherwise, it falls back to OpenCV adaptive thresholding, morphology, and contour extraction. Coverage/area from the fallback is heuristic and must not be interpreted as measured tumor size or clinical segmentation. Both paths carry non-clinical disclaimers.

## 3. Dataset and evaluation evidence

The documented training dataset is the Kaggle Brain Tumor MRI Dataset arranged in `Training/` and `Testing/` folders with `glioma`, `meningioma`, `notumor`, and `pituitary`. Training code keeps the supplied test set intact and splits each training class into 80% train / 20% validation (seed 42). Dataset utilities also exist for validation/organization and separate 70/15/15 splitting; these are utilities and are not the split flow used by the main `models/training.py` trainer.

**Checked-in evaluation artifact:** `data/artifacts/plots/evaluation_metrics.json` reports results on **1,600** test samples (400 per class):

| Metric | Recorded value |
|---|---:|
| Accuracy | **24.81%** |
| Macro precision / recall / F1 | 10.58% / 24.81% / 12.27% |
| Glioma precision / recall / F1 | 25.65% / 93.25% / 40.24% |
| Meningioma precision / recall / F1 | 16.67% / 6.00% / 8.82% |
| Normal precision / recall / F1 | 0% / 0% / 0% |
| Pituitary precision / recall / F1 | 0% / 0% / 0% |
| Macro ROC-AUC | 0.4263 |

This is poor performance and is **not evidence of safe or clinically useful detection**. The JSON does not identify the model artifact/version or evaluation date, so do not claim it describes a currently deployed model. The repository documentation also says the trained `models/exports/best_model.keras` is not tracked; in this checkout the model exports directory contains class-name metadata but no trained classifier weights. Consequently, scan inference is disabled until a trained artifact is supplied. Do not invent a current accuracy score or imply that prediction can be run in this checkout.

`data/artifacts/plots/gradcam_validation/gradcam_validation_report.json` reports 80 samples evaluated and 78 flagged at a 0.4 threshold. Treat this as a warning/validation artifact, not proof of reliable explanations.

## 4. Database and persistence

The app uses **SQLite**, not a remote database. `database/db.py` sets the database path to repository-root `brain_tumour.db`; it is ignored by Git and is not included in this checkout. Connections enable foreign keys and commit on success/roll back on error. `initialize_database()` creates tables and adds compatibility columns for older schemas.

| Table | Purpose |
|---|---|
| `users` | Login identity, bcrypt password hash, role/status, verification and doctor profile fields |
| `otp_records` | Hashed one-time codes, expiry, attempt count, and used state |
| `patient_records`, `patient_profiles` | Patient-linked record and editable profile/context |
| `predictions` | Owner/patient/doctor IDs, image filename and **image BLOB**, class/confidence, per-class probabilities, quality, severity, summaries, model identifiers, segmentation coverage, timestamp |
| `analytics_events` | Events linked to saved predictions |
| `model_versions` | Model/version/path and recorded evaluation metrics |
| `patient_doctor_assignments`, `patient_invitations` | Care relationship state and invitation/consent lifecycle |
| `clinical_notes` | Doctor notes and recommendations linked to a prediction |
| `patient_appointments` | Consultation scheduling and status |
| `audit_logs` | Administrative/security action history |
| `doctor_documents` | Uploaded credential metadata and filesystem path |

The app stores uploaded scan bytes directly in `predictions.image_data`, so the SQLite database can contain sensitive medical images and must be protected/backed up accordingly. Doctor credential files are stored under `uploads/doctor_documents/`. Invitation tokens are stored as hashes and expire after seven days. The OTP path hashes codes and uses a five-minute default lifetime. Passwords are hashed with bcrypt (`authentication/auth.py`).

### Effective schema fields and relationships

The following columns are defined by the table creation statements plus the migrations in `database/db.py`. This describes the schema the application creates; the actual `brain_tumour.db` file is absent from this checkout.

| Table | Columns |
|---|---|
| `users` | `id`, `username`, `email`, `phone`, `password`, `is_verified`, `created_at`, `last_login`, `role`, `status`, `specialization`, `qualification`, `license_no`, `hospital`, `years_experience`, `address`, `verification_notes` |
| `otp_records` | `id`, `phone`, `otp_code` (stored hash for new records), `created_at`, `expires_at`, `is_used`, `attempts` |
| `patient_records` | `id`, `user_id`, `patient_name`, `patient_age`, `patient_gender`, `notes`, `created_at`, `dob`, `address`, `medical_history`, `created_by_doctor_id` |
| `patient_profiles` | `user_id`, `patient_gender`, `dob`, `address`, `medical_history`, `updated_at` |
| `model_versions` | `id`, `model_name`, `model_version`, `model_path`, `accuracy`, `precision_score`, `recall_score`, `f1_score`, `created_at` |
| `predictions` | `id`, `user_id`, `patient_id`, `doctor_id`, `image_filename`, `image_data`, `prediction`, `confidence`, `glioma_prob`, `meningioma_prob`, `pituitary_prob`, `normal_prob`, `severity`, `confidence_label`, `quality_label`, `focus_region`, `ai_summary`, `assistant_text`, `model_name`, `model_version`, `segmentation_coverage`, `created_at` |
| `analytics_events` | `id`, `prediction_id`, `event_type`, `payload` (JSON text), `created_at` |
| `patient_doctor_assignments` | `id`, `patient_id`, `doctor_id`, `status`, `assigned_at`, `created_by` |
| `patient_invitations` | `id`, `patient_id`, `doctor_id`, `token_hash`, `relationship_role`, `institution`, `consent_note`, `status`, `created_at`, `expires_at`, `responded_at` |
| `clinical_notes` | `id`, `prediction_id`, `doctor_id`, `note_content`, `recommendation`, `created_at` |
| `patient_appointments` | `id`, `patient_id`, `doctor_id`, `scheduled_at`, `appointment_type`, `reason`, `status`, `created_at` |
| `audit_logs` | `id`, `user_id`, `action`, `resource`, `details_json`, `timestamp` |
| `doctor_documents` | `id`, `user_id`, `doc_type`, `original_filename`, `stored_filename`, `file_path`, `file_size`, `mime_type`, `status`, `created_at` |

Declared foreign-key relationships:

- `patient_records.user_id` and `patient_profiles.user_id` → `users.id`.
- `predictions.user_id` → `users.id`; `predictions.patient_id` → `patient_records.id`.
- `analytics_events.prediction_id` → `predictions.id`.
- `patient_doctor_assignments.patient_id` and `.doctor_id` → `users.id`, with a unique patient/doctor pair.
- `patient_invitations.patient_id` and `.doctor_id` → `users.id`.
- `clinical_notes.prediction_id` → `predictions.id`; `.doctor_id` → `users.id`.
- `patient_appointments.patient_id` and `.doctor_id` → `users.id`.
- `audit_logs.user_id` and `doctor_documents.user_id` → `users.id`.
- `predictions.doctor_id`, `patient_records.created_by_doctor_id`, and `patient_doctor_assignments.created_by` are added/used by migrations but do not have declared foreign keys in the shown schema.

## 5. Roles, consent, and product features

- **Patient:** upload/view own scans, history and reports, manage profile, see doctor notes, and manage doctor relationships/appointments.
- **Doctor:** pending applications require admin review; approved doctors can manage their roster and scan/review patients only through authorized relationships, add clinical notes, and generate reports.
- **Admin:** review doctor credentials, manage accounts, view system metrics, and access audit logs.

Patients can connect to a verified doctor directly after explicitly consenting in the My Doctors screen. A doctor inviting an existing patient creates a pending invitation that must be accepted before access. The doctor’s direct new-patient onboarding is a separate authorized workflow. `database/db.py` contains the data layer and relationship checks; `app.py` provides routing and workspaces.

Reports are generated in `reports/` and can include scan output and visualizations. Optional online educational report context is in `reports/ai_report.py`; it requires a cloud LLM and Tavily web search configuration. It is not a radiology report and should not turn model output into a diagnosis.

## 6. UI map (screen-by-screen)

The UI is implemented primarily in `app.py` with Streamlit widgets plus custom HTML/CSS for landing and role-specific workspaces. `main()` routes the `page` value in Streamlit session state to page functions. Sidebar choices depend on role and account status; route functions also enforce login/role checks. The browser query parameters support login-session restoration and accepting an invitation link.

### Public and authentication screens

- **Home / landing (`page_home`)**: full-width marketing page with NeuroScan AI brand, anchor links for “How it works”, “For patients”, and “For doctors”, login/create-account actions, hero artwork, patient/doctor workspace cards, three workflow steps, care-team benefits, safety/access messaging, and a final create-account call to action. Its custom CSS hides the Streamlit sidebar and adapts to narrow screens.
- **Register (`page_register`)**: role radio for Patient or Doctor; first/last name, email, phone, password, terms/privacy checkbox, and create-account button. Doctor selection adds specialty, qualification, registration number, hospital, experience, address, required degree/license uploads, and optional ID upload. Doctors receive a pending-verification message. Administrator account creation is invitation-only.
- **Login (`page_login`)**: email and password form, sign-in button, links to password recovery and registration. Successful login routes by role/status. If `DEMO_MODE` is on, quick-login cards are shown for patient, approved doctor, pending doctor, and admin.
- **Forgot password (`page_forgot_password`)**: email request for a one-time recovery code, then code/new-password/confirmation fields and update button. In development without SMTP configuration, the page tells the user to check the server output for the code.
- **About (`page_about`)**: short platform overview and educational/research medical disclaimer.
- **Invitation acceptance (`page_accept_invitation`)**: shows doctor, specialty, institution, relationship type, and invitation message. The patient can log in, create a password if needed, explicitly consent and accept, or decline. Invalid/expired invitations and wrong-account sign-ins show errors.

### Patient workspace

The patient sidebar contains **Dashboard, Upload MRI, Scan History, Reports, My Doctors, Consultation, Mastishka AI, Profile**, help/support, and logout.

- **Dashboard (`page_dashboard`, patient branch)**: four counts (MRI scans, reports available, care team, awaiting clinician review), shortcuts to upload/history/reports, latest scan preview and model output, care-team summary, recent history/review table, clinician notes, and links to doctors/consultation/Mastishka. Empty states direct the patient to upload a first scan. Demo patient data is labelled illustrative.
- **Upload MRI (`page_upload`)**: JPG/JPEG/PNG file picker, 10 MB limit, expandable preprocessing/Grad-CAM/region-highlight options, preview, MRI checks, and Analyze MRI button. If model weights are missing, analysis is warned about and disabled. On results, the screen shows predicted class, confidence, severity, image quality, class probability chart, low-confidence warning when applicable, AI summary, optional preprocessing/histogram visuals, original/preprocessed/Grad-CAM/segmentation images, and a PDF download. Non-patient logged-in users also see optional patient name/age/sex/notes fields.
- **Scan History (`page_history`)**: searchable list/table of saved scans and a selected-scan detail view with image, prediction/confidence, quality/model, AI summary, clinician review notes, and link to the related report. Empty state offers an upload action.
- **Reports (`page_patient_reports`)**: summary counts for scans/review status, scan selector, report list/status labels, selected report preview with image and limitations, clinician notes if present, and PDF download. AI report and clinician note are distinguished; the UI warns that the AI report is not a signed clinical interpretation.
- **My Doctors (`page_patient_doctors`)**: active relationships with doctor contact/specialty and a schedule-consultation action; directory of verified doctors, consent checkbox, and connect button. Patient consent activates the selected relationship and grants scan/report access.
- **Consultation (`page_patient_doctor_consultation`)**: upcoming appointment details and confirmed cancellation control, scheduling form (doctor, date, half-hour time slot, video/in-person type, reason), appointment history, and recent clinical feedback. Scheduling is unavailable until an active doctor relationship exists.
- **Profile (`page_profile`, patient branch)**: read-only registered name/contact details; editable date of birth, sex, address, and optional medical history; password-change form; privacy/care-team summary and shortcut to manage doctors.

### Doctor workspace

The approved doctor sidebar contains **Clinical Dashboard, My Patients, Add Patient, Scan Patient, Reports, Training Hub, Mastishka AI, Profile**, and logout.

- **Clinical Dashboard (`page_doctor_dashboard`)**: counts for patients, scans awaiting review, notes saved, and consultations today; upcoming appointments; patient search/selector; invite shortcut; selected patient details; JPG/PNG scan uploader and Analyze MRI action; selected scan review with original/preprocessed/Grad-CAM/segmentation panels, class probabilities, summary, disclaimer, clinical note form, and PDF download. It also shows patient scan history, evaluation snapshot, and scan-context Mastishka shortcuts. Upload/review controls stay unavailable without an accepted patient relationship; analysis is disabled if model weights are missing.
- **My Patients (`page_doctor_patients`)**: relationship/review counts, search field, review-status filter, Add Patient action, directory table and patient selector. Selected patient view includes contact/context, scan list, scan/reports/relationship actions, scan and note counts, quality, and a confidence history chart.
- **Add Patient (`page_doctor_add_patient`)**: tabs for finding an existing patient and registering a new one. Existing-patient flow searches by name/email/phone/patient ID, then collects relationship role, institution, invitation note, and authorization confirmation before sending an invitation. New-patient form collects identity/contact, DOB/sex/address/history and authorization, creates the account, and emails temporary credentials. A lower table displays invitations awaiting patient acceptance.
- **Scan Patient (`page_doctor_scan_patient`)**: accepted-patient selector, patient code, upload control and analysis button. After scanning, the clinical-review view shows workflow progress, output/probability panels, patient context, four image panels, AI summary/disclaimers, existing notes, independent clinical observation/recommendation form with acknowledgment, and PDF report download.
- **Reports (`page_doctor_reports`)**: report/review/patient counts, patient and review-status filters, search, result table, filtered CSV download, report detail selector, AI output and notes, independent clinical review form, and PDF download. Results are limited to assigned patients.
- **Training Hub (`page_training`)**: saved accuracy/macro-F1/sample-count metrics, tumor recall highlights, per-class precision/recall/F1 table, confusion matrix, ROC curves, and optional model-comparison leaderboard/chart. It displays saved evaluation outputs; it is **not** a live training control.
- **Profile (`page_profile`, approved doctor branch)**: verification/phone/patient/document counts; tabs for Professional profile and Account security; read-only verified specialty/qualification/license, editable hospital/address/experience, downloadable credential files, and password-change form.
- **Pending doctor screens**: pending dashboard explains review status and links to profile/assistant. Pending profile shows read-only identity/professional information and submitted credential status; its “Save changes” button currently reports that the profile is already saved. Pending “Mathiksha AI” is a restricted general Q&A panel with suggested questions and a privacy warning; patient scans and clinical tools are unavailable until approval.

### Administrator workspace

The admin sidebar contains **Admin Console, Doctor Verification, User Management, System Metrics, Audit Logs, Profile**, and logout.

- **Admin Console (`page_admin_dashboard`)**: account/doctor summary metrics, pending doctor verification queue with review shortcut, illustrative scan-volume chart, and system-health panel.
- **Doctor Verification (`page_admin_doctor_verification`)**: applications needing attention with credential/profile details and downloadable uploaded files. Admin can enter a review note and approve, reject, request additional information, or suspend; actions are audit-logged where implemented.
- **User Management (`page_admin_user_management`)**: account search, directory table, selected account, status selector, and Save access change action.
- **System Metrics (`page_admin_system_metrics`)**: registered-user and MRI counts, scan-volume and class-distribution charts, plus service-status table.
- **Audit Logs (`page_audit_logs`)**: latest audit events in a table with timestamp, user, role, action, resource, and details.
- **Profile (`page_profile`, admin branch)**: read-only identity/contact display, preference toggles, and security/MFA presentation.

**UI interpretation caveat:** Some admin dashboard health labels and metrics are presentation values rather than measured monitoring (for example, the page displays “All systems operational” and “99.9%” availability). Preference/MFA toggles and the admin “Change password” button are also rendered without a persistence/action handler in this page. Do not treat these as live service telemetry or completed settings changes.

### Shared UI states and conventions

- Workspaces use role-specific headers, navigation styles, cards, metric tiles, and clinical/patient/admin callouts; most workspaces use the sidebar while the public landing page does not.
- Logged-out users are directed to sign in for protected screens. Missing records, unavailable images/model files, empty lists, invalid forms, and pending consent have explicit UI messages or disabled actions.
- “Confidence”, “severity”, model attention, and image highlights are presented as decision support; multiple screens explicitly state they are not a diagnosis. Clinical notes are independent clinician-entered content and do not validate the AI result or constitute a digital signature.
- Streamlit session state holds current page, selected scan/patient, some chat history, and post-inference result images. Persisted scan history and clinical records are read from SQLite.

## 7. Mastishka assistant

The `chatbot/` package provides an optional medical-information assistant:

- It retrieves from local CSV/JSON knowledge-base files using a hybrid score: 50% keyword/synonym overlap and 50% TF-IDF similarity (word 1–2 grams plus character 3–4 grams).
- When configured, it can use OpenAI, Gemini, Anthropic, or Ollama for response generation. With no cloud provider, it can use local retrieval/fallback responses.
- It includes emergency/self-diagnosis safeguards, source context, and PII pattern sanitization before LLM prompts. Sanitization is a precaution, not a guarantee of anonymization; do not send identifiable medical information to external providers.
- Web search is optional and uses Tavily when configured.

See `chatbot/README.md`, `chatbot/retriever.py`, and `chatbot/llm_client.py` for implementation details.

## 8. Run, train, and test

- Install Python 3.10 or 3.11 and `pip install -r requirements.txt`.
- Run the web app: `python -m streamlit run app.py`.
- Supply the dataset as described in `DATASET.md`; train using `python model/train.py --dataset_zip "C:\\path\\to\\archive.zip"` or place the expected archive layout under `data/raw/archive/`.
- The trainer writes model exports, metadata, logs, checkpoints, and plots. Supply `models/exports/best_model.keras` (and relevant metadata/calibration artifacts) to enable application inference.
- Run tests with `python -m pytest tests`. Tests cover upload validation, inference result shape/calibration, database persistence, auth, patient workflows, reports, and chatbot behavior. Some tests use mocks or synthetic data; passing them does not establish real-world model accuracy.
- Deployment guidance is in `DEPLOYMENT.md`. This is a persistent-server Streamlit app, not a Flask/Vercel serverless app.

## 9. Important limitations and instructions to future agents

1. Never describe this as a medical-grade or clinically validated diagnostic system. Displayed labels, confidence, heatmaps, and overlays require qualified clinician review.
2. Do not call segmentation coverage a tumor measurement; the default may be an image-processing heuristic.
3. Do not state an accuracy better than the evidence supports. The checked-in test metric is 24.81%, with zero recorded recall for Normal and Pituitary, and may not correspond to current weights.
4. A trained classifier and SQLite database are absent from this checkout. Do not assume inference or saved user data is available until the needed artifacts are supplied.
5. The codebase has multiple related utilities and historical docs; check the current implementation before changing or describing behavior. Keep patient data, uploaded images, credentials, and secrets private.

## 10. Work completed and what to improve next

### Completed in the current codebase

- Built the Streamlit public landing page, registration/login/recovery screens, role-aware navigation, patient/doctor/admin workspaces, and account profiles.
- Implemented four-class transfer-learning model construction, training/evaluation scripts, prediction result formatting, confidence calibration, and a guarded model loader.
- Implemented JPG/PNG upload validation, MRI-like image checks, 224 × 224 preprocessing, quality heuristics, Grad-CAM, and U-Net/heuristic region-highlighting paths.
- Implemented SQLite schema/CRUD flows for accounts, scan records, relationships/consent, notes, appointments, audit events, model versions, and doctor credential metadata.
- Implemented PDF reporting, a model-evaluation Training Hub, and Mastishka's local retrieval plus optional LLM/web-search paths.
- Added automated tests for several software workflows. Tests using mocks/synthetic data verify software behavior, not real-world scan accuracy.

### Recommended improvements, in priority order

1. **Fix and re-measure classifier performance before presenting it as useful.** First reproduce the 24.81% result with a known model, class-index mapping, and fixed dataset. Investigate why Normal and Pituitary recall are zero, inspect the confusion matrix and per-class errors, and retrain/tune using only training and validation data.
2. **Keep the final test set independent.** `models/training.py` evaluates each backbone on the test generator and uses test F1 to select the “best” backbone. Select models using validation metrics instead, then evaluate the chosen model once on an untouched test set. Also verify duplicate/leakage checks and record dataset versions/splits.
3. **Make model releases reproducible.** Supply the actual trained weights and matching class-name, model-metadata, and calibration files; record dataset/split IDs, code version, backbone, date, and metrics. Add a startup/readiness check that reports missing or mismatched artifacts clearly.
4. **Validate with more than accuracy.** Report confusion matrix, per-class precision/recall/F1, sensitivity/specificity, ROC-AUC, calibration/ECE, confidence intervals, and performance on external data. Have qualified reviewers evaluate representative errors before making efficacy claims.
5. **Validate visual explanations and segmentation.** The saved Grad-CAM check flags 78 of 80 samples; investigate these flags and validate localization with expert review. For segmentation, use annotated masks, train/package the U-Net if appropriate, and report Dice/IoU against ground truth. Clearly label heuristic output as a non-clinical illustration.
6. **Improve imaging support and workflow.** The upload UI handles 2D JPG/PNG only; evaluate appropriate DICOM/NIfTI and multi-slice workflows, medical-image metadata handling, image orientation, and scanner/site variation before claiming broad MRI support.
7. **Harden for real deployment.** The current database is a local SQLite file containing scan image BLOBs. Define access controls, encryption, retention/deletion, backups, audit/incident procedures, and consent/privacy requirements. Replace development/simulated delivery paths with production-tested email/SMS providers and keep secrets in managed configuration.
8. **Separate prototype UI from live operational claims.** Replace illustrative admin health/availability values with measured telemetry, and connect preference/security controls to real saved settings or label them as nonfunctional mockups.

## 11. Closing summary

NeuroScan AI is a Streamlit application that combines a transfer-learning MRI image classifier with scan visualizations, SQLite-backed user/patient workflows, PDF reporting, and an optional medical-information assistant. Its model-training design compares four CNN backbones, but the currently checked-in evaluation artifact reports only 24.81% accuracy and the trained weights are missing from this checkout. The database schema is defined in code, but its SQLite data file is also absent. Treat the application and its generated outputs as an educational prototype; do not present its predictions or overlays as clinical diagnoses.
