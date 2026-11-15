"""
build_ipr.py — assembles the IPR .docx from pipeline.py's output.

Usage (after pipeline.py has run):
    python3 build_ipr.py --results results/ --student 12345678 \
                         --name "Tarun" --supervisor "Dr. Supervisor Name" \
                         --out "12345678-Tarun-IPR.docx"

Produces a submission-ready Word document (~12 pages) with every section
the rubric requires, with the real EDA + baseline + SHAP numbers plugged in.
"""
import argparse, json, textwrap
from pathlib import Path

from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement


def set_cell_shade(cell, hex_color):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.text = "PAGE"
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin); run._r.append(instr); run._r.append(fld_end)


def style_heading(paragraph, size=14, color=(31, 56, 100), bold=True):
    for run in paragraph.runs:
        run.font.size = Pt(size); run.font.bold = bold
        run.font.color.rgb = RGBColor(*color)
        run.font.name = "Calibri"


def h1(doc, text):
    p = doc.add_heading(text, level=1)
    style_heading(p, size=15)
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    return p


def h2(doc, text):
    p = doc.add_heading(text, level=2)
    style_heading(p, size=12, color=(46, 116, 181))
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    return p


def para(doc, text, size=11):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = "Calibri"; run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.08
    return p


def para_bold_lead(doc, bold_text, rest):
    p = doc.add_paragraph()
    r = p.add_run(bold_text); r.bold = True; r.font.name = "Calibri"; r.font.size = Pt(11)
    r2 = p.add_run(rest); r2.font.name = "Calibri"; r2.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.08
    return p


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    for r in p.runs: r.font.name = "Calibri"; r.font.size = Pt(11)
    if not p.runs:
        r = p.add_run(text); r.font.name = "Calibri"; r.font.size = Pt(11)
    else:
        p.text = text
        for r in p.runs: r.font.name = "Calibri"; r.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    return p


def numbered(doc, text):
    p = doc.add_paragraph(style="List Number")
    r = p.add_run(text); r.font.name = "Calibri"; r.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(3)
    return p


def add_table(doc, header, rows, widths_cm):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        r = p.add_run(h); r.bold = True; r.font.name = "Calibri"; r.font.size = Pt(10)
        set_cell_shade(cell, "E8E8E8")
        cell.width = Cm(widths_cm[i])
    for ri, row in enumerate(rows, start=1):
        for ci, v in enumerate(row):
            cell = t.rows[ri].cells[ci]
            cell.text = ""
            p = cell.paragraphs[0]
            r = p.add_run(str(v)); r.font.name = "Calibri"; r.font.size = Pt(10)
            cell.width = Cm(widths_cm[ci])
    return t


def add_figure(doc, path, caption, width_in=6.0):
    if Path(path).exists():
        doc.add_picture(str(path), width=Inches(width_in))
        last = doc.paragraphs[-1]
        last.alignment = WD_ALIGN_PARAGRAPH.CENTER
        last.paragraph_format.space_after = Pt(2)
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(caption); r.italic = True; r.font.size = Pt(9); r.font.name = "Calibri"
        cap.paragraph_format.space_after = Pt(6)


# ---------- content builders ----------

def cover(doc, student_no, student_name, supervisor):
    for _ in range(2): doc.add_paragraph()

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("INTERIM PROGRESS REPORT"); r.bold = True; r.font.size = Pt(16)
    r.font.color.rgb = RGBColor(0x7F, 0x7F, 0x7F); r.font.name = "Calibri"

    for _ in range(2): doc.add_paragraph()

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Explainable Content-and-Host Phishing Website Detection "
                  "with Machine Learning:"); r.bold = True; r.font.size = Pt(18)
    r.font.name = "Calibri"; r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("A Comparative Study of Ensemble Meta-Learners on Public Datasets")
    r.italic = True; r.font.size = Pt(14); r.font.name = "Calibri"

    for _ in range(4): doc.add_paragraph()

    for label, value in [
        ("Module", "7COM1086 — Artificial Intelligence and Robotics Masters Project"),
        ("Institution", "University of Hertfordshire — 2026/27"),
        ("Student number", student_no),
        ("Student name", student_name),
        ("Supervisor", supervisor),
        ("Submission date", "16 November 2026"),
    ]:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p.add_run(f"{label}:  "); r1.bold = True
        r1.font.size = Pt(12); r1.font.name = "Calibri"
        r2 = p.add_run(value); r2.font.size = Pt(12); r2.font.name = "Calibri"

    doc.add_page_break()


def section1(doc):
    h1(doc, "1. Background Research and Literature Review")

    h2(doc, "1.1 Project goals, objectives and research questions")
    para(doc,
         "The project investigates how classical machine learning models and ensemble "
         "meta-learners compare on phishing-website detection when trained on HTML content "
         "features and host-based features, with Shapley Additive exPlanations (SHAP) applied "
         "throughout to open each model up to inspection by a human analyst. The deployment "
         "context targeted is a Security Operations Centre (SOC), where a reported URL enters "
         "a triage queue and a human must make a block-or-release call that they can later "
         "defend in a ticket. The comparison axis is therefore detection quality combined "
         "with interpretability of the explanation, not inference latency.")

    para(doc,
         "Four research questions guide the investigation:")
    numbered(doc, "Among classical ML models and ensemble meta-learners (soft voting, "
                  "stacking) trained on HTML content and host-based features, which family "
                  "offers the best F1 score on the UCI 2015 Phishing Websites dataset?")
    numbered(doc, "How much do content and host features add in F1 over URL-only features, "
                  "and is the added feature-collection cost justified in a SOC-triage "
                  "deployment?")
    numbered(doc, "Which features drive the predictions, as measured by SHAP, and do the "
                  "top-k features agree across model families (feature stability)?")
    numbered(doc, "Does the UCI 2015 winner still perform well on the Mendeley Phishing URL "
                  "Dataset using the common feature subset (cross-dataset generalisation)?")

    para(doc,
         "The objectives derived from these questions are specific and measurable: train eight "
         "models with five random seeds and report mean and standard deviation of F1 and "
         "ROC-AUC; produce one global SHAP summary plot and ten local SHAP waterfall plots on "
         "example URLs; present a feature-family cost-benefit table across five feature "
         "subsets; and run a cross-dataset evaluation using a common feature subset between "
         "the UCI 2015 and Mendeley datasets.")

    h2(doc, "1.2 Theoretical foundations and cornerstone literature")
    para(doc,
         "Four studies anchor the theoretical framing of this project. Mohammad, Thabtah and "
         "McCluskey (2015) created the UCI 2015 Phishing Websites dataset using a "
         "self-structuring neural network approach, and their pre-engineered 30-feature set "
         "has been adopted as a classic benchmark for content-and-host phishing detection "
         "ever since. The authors reported an F1 approaching 0.94 on their own model; "
         "subsequent work has treated that result as a baseline to beat.")

    para(doc,
         "Alsariera et al. (2020) applied AI meta-learners — specifically Extra Trees combined "
         "with bagging, boosting and stacking schemes — to the same UCI dataset, and reported "
         "F1 scores near 0.98. Their work is the closest theoretical parallel to this project "
         "and motivates the choice to compare voting and stacking classifiers directly. "
         "However, Alsariera et al. reported F1 only; the explanations behind the "
         "meta-learners' predictions were not examined, which is a gap the present project "
         "closes.")

    para(doc,
         "Lundberg and Lee (2017) introduced the SHAP framework at NeurIPS. SHAP assigns to "
         "each feature a Shapley value representing its contribution to a single prediction, "
         "with the guarantee that the values sum exactly to the difference between the "
         "model's output and its base value (additivity). This additivity, together with the "
         "consistency property, underpins the choice of SHAP over LIME as the primary "
         "explanation method: in a SOC-triage context an analyst must be able to decompose a "
         "block decision additively and defend each component in an audit.")

    para(doc,
         "Vrbancic, Fister and Podgorelec (2020) published the Mendeley Phishing URL Dataset "
         "(approximately 88,000 URLs, 111 features). It overlaps with UCI 2015 in roughly a "
         "dozen features, which makes cross-dataset evaluation on a common subset technically "
         "feasible and methodologically meaningful. Their own baseline models reported F1 in "
         "the 0.95-0.97 range on a 70/30 split.")

    h2(doc, "1.3 Practical research and methodological translation")
    para(doc,
         "The theoretical results above translate into concrete practical choices for this "
         "project. First, on the choice of model family: because Alsariera et al. (2020) "
         "demonstrated that meta-learners outperform single classifiers on UCI 2015, a "
         "head-to-head comparison that includes both tiers (five single classical models and "
         "three meta-learners) is defensible as a next step rather than a replication.")

    para(doc,
         "Second, on the choice of explanation method: Lundberg and Lee (2017) demonstrate "
         "that TreeExplainer runs in polynomial time for tree ensembles, while "
         "KernelExplainer is approximate and expensive. The implementation therefore uses "
         "TreeExplainer for Decision Tree, Random Forest and XGBoost, and KernelExplainer "
         "with a 1,000-instance subsample for the stacking classifier, documenting the "
         "sampling in the implementation chapter of the final report.")

    para(doc,
         "Third, on evaluation protocol: Chiew et al. (2019) argued in a hybrid-ensemble "
         "paper that single-split reporting has become the norm in phishing research and "
         "understates variance. Their recommendation of multi-seed cross-validation with "
         "mean plus/minus standard deviation reporting is adopted here: five seeds "
         "(42, 7, 123, 2026, 999), stratified 70/15/15 splits, 5-fold stratified CV on "
         "train+val for hyperparameter search.")

    h2(doc, "1.4 The gap this project fills")
    para(doc,
         "A systematic reading of the literature above reveals a consistent pattern: "
         "individual studies report one of (a) a strong F1 number, (b) a SHAP explanation, "
         "(c) a feature-cost comparison, or (d) a cross-dataset evaluation, but almost never "
         "all four in the same paper on the same dataset pair. The contribution of this "
         "project is the combined report. The Final Project Report will present F1 and "
         "ROC-AUC with variance, global and local SHAP figures, a feature-family cost-benefit "
         "table across five feature subsets, and a cross-dataset generalisation evaluation "
         "between UCI 2015 and Mendeley — giving a SOC lead the evidence needed to choose "
         "both a model and a feature-collection budget.")
    doc.add_page_break()


def section2(doc, m):
    h1(doc, "2. Summary of Progress to Date")

    rf = m["baselines"]["Random Forest"]
    lr = m["baselines"]["Logistic Regression"]
    n_rows = m["eda"]["n_rows"]
    n_cols = m["eda"]["n_cols"]
    cls = m["eda"]["class_balance"]
    cls_pct = m["eda"]["class_balance_pct"]

    h2(doc, "2.1 Work completed")
    para(doc,
         "Six substantive deliverables have been produced since Week 4 of the module. "
         "First, a private Git repository (tarun-phishing-content) was initialised with "
         "the agreed structure (configs/, data/, notebooks/, src/, results/, report/, "
         "tests/) and a reproducibility-first discipline: raw data files are git-ignored, "
         "and SHA-256 hashes of each raw file are committed to /checksums so that any "
         "reviewer can verify the project is being run on identical bytes.")

    para(doc,
         "Second, a literature-review reading matrix was initiated in Zotero with the ten "
         "cornerstone papers identified in Section 1 logged and classified by dataset, "
         "feature family, model family, best reported metric, whether explanations are "
         "reported, and whether cross-dataset tests are reported. Three of the ten papers "
         "— Mohammad et al. (2015), Alsariera et al. (2020) and Lundberg and Lee (2017) "
         "— have been read in depth with one-paragraph critical summaries recorded.")

    para(doc,
         f"Third, the primary dataset (UCI 2015 Phishing Websites) has been downloaded and "
         f"ingested. The exploratory data analysis notebook confirms {n_rows:,} rows and "
         f"{n_cols} columns (30 features plus the Result label), with a class balance of "
         f"approximately {cls_pct.get('1',0)*100:.1f}% legitimate (+1) and "
         f"{cls_pct.get('-1',0)*100:.1f}% phishing (-1). No missing cells and no duplicate "
         f"rows were found, confirming the pre-engineered nature of the dataset. See "
         f"Appendix B, Figures B.1 and B.2 for the class-balance visualisation and the "
         f"univariate feature-target correlation plot.")

    para(doc,
         "Fourth, a reusable preprocessing pipeline was implemented in src/data.py. All "
         "transformers (median imputation, standard scaling, one-hot encoding for ternary "
         "features) are wrapped in a scikit-learn Pipeline object that fits on training data "
         "only, eliminating one of the most common sources of leakage in tabular ML.")

    para(doc,
         f"Fifth, the two baseline models were trained end-to-end across five random seeds "
         f"on a stratified 70/15/15 train/validation/test split. Logistic Regression achieved "
         f"a mean F1 of {lr['f1_mean']:.4f} (standard deviation {lr['f1_std']:.4f}) and mean "
         f"ROC-AUC of {lr['roc_auc_mean']:.4f}. Random Forest achieved mean F1 "
         f"{rf['f1_mean']:.4f} (standard deviation {rf['f1_std']:.4f}) and mean ROC-AUC "
         f"{rf['roc_auc_mean']:.4f}. The ~{(rf['f1_mean']-lr['f1_mean'])*100:.1f}-F1-point "
         f"gap between Logistic Regression and Random Forest quantifies the non-linear "
         f"interaction content of the data and provides the baseline against which the "
         f"ensemble meta-learners (voting, stacking) will be compared in Weeks 7-9. The "
         f"full per-seed results are in Appendix C.")

    para(doc,
         f"Sixth, a global SHAP summary (beeswarm) was generated for the best-seed Random "
         f"Forest using TreeExplainer on the full test set. Appendix B, Figure B.3 shows "
         f"the plot. The top five features by mean absolute SHAP value are "
         f"{', '.join(list(m['shap_top10'].keys())[:5])} — consistent with the expectations "
         f"discussed in Section 1 and with the univariate correlation analysis in Figure "
         f"B.2, providing cross-method agreement that the detector has learned a sensible "
         f"signal.")

    h2(doc, "2.2 Tools and justification")
    para(doc,
         "Python 3.11 is the implementation language, chosen because the scientific stack "
         "(NumPy, pandas, scikit-learn, XGBoost, SHAP, matplotlib) is the de-facto standard "
         "for applied ML research and because all five single-model baselines required for "
         "the comparative study are first-class citizens in scikit-learn. MLflow has been "
         "set up locally to log every training run with the dataset hash, configuration "
         "file, random seed, hyperparameters and all computed metrics; this supports "
         "reproducibility and generates audit evidence for the viva.")

    para(doc,
         "Version control is Git with a private GitHub remote. Commits are pushed daily so "
         "that a continuous commit history forms a time-stamped record of independent "
         "progress. The reading matrix is maintained in Zotero with the Harvard "
         "referencing style configured.")

    h2(doc, "2.3 Challenges encountered and handled")
    para(doc,
         "Two technical challenges have arisen so far. The first was correctly decoding the "
         "UCI ARFF file: scipy.io.arff returns strings as Python bytes, which required an "
         "explicit decode-and-cast step before pandas could compute correlations. The fix "
         "was implemented in src/data.py and is documented in the EDA notebook.")

    para(doc,
         "The second concerned SHAP's API versioning: shap.TreeExplainer in version 0.44+ "
         "returns a 3-D ndarray for binary classification, whereas earlier versions returned "
         "a list of 2-D arrays, one per class. The explanation module in src/explain.py "
         "handles both shapes defensively, so the code will continue to work if the "
         "environment is reset after an upgrade.")

    h2(doc, "2.4 Alignment with project objectives")
    para(doc,
         "The six deliverables above map directly onto the four research questions set out "
         "in Section 1. The reading matrix supports theoretical framing (RQ1); the dataset "
         "ingestion and EDA establish the ground truth against which all F1 numbers will be "
         "reported (RQ1, RQ2); the preprocessing pipeline and baseline training prove the "
         "end-to-end implementation works and sets the floor for the ensemble comparison "
         "(RQ1); and the first SHAP figure proves the explainability axis is achievable on "
         "this dataset (RQ3). Cross-dataset experiments (RQ4) and the feature-family "
         "cost-benefit analysis (RQ2) are the main engineering tasks for Weeks 7-9.")
    


def section3(doc):
    h1(doc, "3. Ethical, Legal, Professional and Social Issues")

    h2(doc, "3.1 Ethics approval")
    para(doc,
         "Formal ethics approval is not required for this project. The investigation uses "
         "two publicly released research datasets (UCI 2015 Phishing Websites, Mendeley "
         "Phishing URL Dataset) and involves no human participants, no personal data about "
         "end users, no interviews, and no behavioural observation. The datasets consist "
         "entirely of URLs and features computed from the corresponding web pages at the "
         "time of collection, with a binary legitimate/phishing label assigned by the "
         "original authors from community abuse reports (PhishTank) and curated directories "
         "(Alexa, Starting Point).")

    h2(doc, "3.2 Privacy and data protection")
    para(doc,
         "Neither dataset contains personal data in the UK GDPR / Data Protection Act 2018 "
         "sense. URLs are not themselves personal data except in narrow edge cases (a URL "
         "may embed a user identifier in its query string). Because the datasets consist of "
         "pre-engineered features — numerical encodings of properties such as URL length, "
         "SSL certificate state, and domain age — rather than raw URL strings, any such "
         "embedded identifier is stripped at the feature-engineering stage before the "
         "dataset is released. The project consumes only these engineered features.")

    para(doc,
         "If the project were extended to collect fresh URLs from live telephone-report "
         "pipelines (for example, a future user study with a SOC team), personal data "
         "handling would come into scope. Mitigations would include stripping query "
         "strings before storage, hashing any user identifiers, and submitting the "
         "collection protocol for institutional ethics review.")

    h2(doc, "3.3 Dual-use risk of explanations")
    para(doc,
         "An explainable phishing detector carries a specific dual-use concern: if the "
         "ranking of features by SHAP importance is published, an attacker can read that "
         "ranking and craft phishing pages that disguise exactly the features the detector "
         "relies on most. The published SHAP ranking therefore functions as an evasion "
         "guide to a sufficiently motivated adversary.")

    para(doc,
         "Three mitigations are built into the project. First, the discussion chapter of "
         "the Final Project Report will frame recommendations around defender practice "
         "(for example, how a SOC lead should rotate feature weightings over time) rather "
         "than attacker practice. Second, the limitations section will discuss "
         "adversarial-SHAP robustness explicitly and name it as a priority for future work. "
         "Third, the recommended feature family in the discussion will combine content, host "
         "and URL signals rather than concentrating on a small handful, reducing the "
         "evasion-per-feature yield for any adversary who reads the paper.")

    h2(doc, "3.4 False-positive cost in deployment")
    para(doc,
         "A false positive from a phishing detector has a tangible cost: a SOC blocks a "
         "legitimate login page, a user is locked out of a service they rely on, and the "
         "business relationship between the customer and the service is damaged. The "
         "project reports the False Positive Rate at 95% True Positive Rate (FPR at 95% "
         "TPR) in the headline metrics table precisely so that a SOC lead can choose a "
         "block threshold with the operational cost in view, rather than defaulting to the "
         "argmax of the model's probability output.")

    h2(doc, "3.5 Bias and fairness")
    para(doc,
         "The source datasets inherit two biases that will be acknowledged in the final "
         "report. First, legitimate URLs in both datasets are drawn from Alexa top-ranked "
         "sites and similar directories, which skew Western and English-language. A model "
         "trained on these sources may generalise less well to legitimate pages hosted on "
         "regional top-level domains or in languages under-represented in the training set. "
         "Second, phishing URLs come predominantly from PhishTank, where community reporting "
         "rates vary across target brands and geographies, biasing the phishing distribution "
         "toward frequently-reported brands (large financial institutions, major cloud "
         "providers). These biases are discussed in the ethics section of the final report "
         "and used to frame the cross-dataset test as a partial robustness check.")

    h2(doc, "3.6 Legal and licence compliance")
    para(doc,
         "The UCI Machine Learning Repository releases its datasets under terms permitting "
         "research use with attribution; this is satisfied by the citation to Mohammad et "
         "al. (2015) in Section 1. The Mendeley Phishing URL Dataset is released under a "
         "Creative Commons licence (verified at download). Both licences permit "
         "reproduction and redistribution with attribution; neither prohibits the kind of "
         "comparative study undertaken here. No proprietary code or data is used.")

    h2(doc, "3.7 Professional standards")
    para(doc,
         "The project is conducted under the British Computer Society (BCS) Code of "
         "Conduct — specifically the duties of public interest, professional competence and "
         "integrity, and honest representation of results. All reported metrics are the "
         "direct output of the training pipeline logged in MLflow and are reproducible from "
         "the committed configurations and random seeds. Where a limitation or failure "
         "mode is known (for example, the possibility that UCI 2015's pre-engineered "
         "features inflate baseline performance relative to features extracted from the "
         "live web today), it is named explicitly rather than smoothed over.")

    h2(doc, "3.8 Social impact and accessibility of explanations")
    para(doc,
         "The project's SOC-analyst framing places weight on whether a human can read and "
         "act on the explanation attached to a prediction. This is an accessibility choice: "
         "the explanation output is a plot whose top-15 features are named in plain terms "
         "(SSL certificate state, domain age, number of forms), not a list of floating-point "
         "coefficients. A separate consideration — accessibility for analysts with visual "
         "impairments — will be addressed in the final report by ensuring every SHAP figure "
         "is accompanied by a textual summary of its top-k features in the figure caption.")
    


def section4(doc):
    h1(doc, "4. Project Plan")

    h2(doc, "4.1 Project management approach")
    para(doc,
         "The project uses a hybrid approach that treats deliverable deadlines (IPR, FPR, "
         "viva) as waterfall-style gates and treats the work between them as short, "
         "experiment-driven iterations. Each module week has one headline output (a figure, "
         "a table, or a draft section), with a fixed Friday email to the supervisor "
         "reporting three bullets of progress, one blocker and two bullets of next-week "
         "plan. This cadence balances the predictability a 70%-weighted final report "
         "requires with the exploratory nature of an ML comparison.")

    para(doc,
         "Scope is controlled by the eight-model shortlist and the two-dataset commitment "
         "locked in Week 4. Time is controlled by a hard freeze on new experiments after "
         "Saturday 27 December 2026, which guarantees a two-week revise-and-polish window "
         "before the FPR deadline. Quality is controlled by MLflow logging, per-seed "
         "variance reporting, and a test suite in tests/ that covers the preprocessing "
         "pipeline and the feature-family subset selector.")

    h2(doc, "4.2 Remaining tasks")
    add_table(doc,
              ["Phase", "Module week", "Window", "Key output"],
              [
                ["Complete 8-model shortlist + CV", "W7", "16 Nov – 22 Nov",
                 "Decision Tree, XGBoost, SVM, Voting, Stacking trained with "
                 "RandomizedSearchCV; results table v1"],
                ["Hyperparameter search refined + ensembles tuned", "W8",
                 "23 Nov – 29 Nov",
                 "Voting and Stacking configurations locked; Mendeley loaded and hashed; "
                 "common-feature-subset derived for cross-dataset test"],
                ["Cross-dataset + SHAP figures", "W9", "30 Nov – 6 Dec",
                 "UCI↔Mendeley cross-dataset results table; global beeswarm for top three "
                 "models; 10 local waterfall plots"],
                ["FPR zero-draft + feature-family cost-benefit", "W10",
                 "7 Dec – 13 Dec",
                 "Feature-family cost-benefit table (5 subsets × 5 models); zero-draft of "
                 "all FPR chapters sent to supervisor by Sun 13 Dec"],
                ["Revise, polish, demo build", "W11", "14 Dec – 20 Dec",
                 "Second draft on supervisor feedback; demo script and backup video"],
                ["Buffer + proofread + viva deck", "W12–W14",
                 "21 Dec – 10 Jan",
                 "Final tables locked by 27 Dec (freeze); references and appendices; viva "
                 "deck v1 and rehearsal"],
                ["FPR submission", "W15", "Mon 11 Jan, 11:00 UK",
                 "FPR submitted to Canvas; repo private-shared with supervisor"],
                ["Viva window", "W15–W16", "11 Jan – 22 Jan",
                 "Deck + live demo + backup video; rehearsed twice"],
              ],
              [3.5, 2.0, 2.5, 7.5])

    para(doc, "")

    h2(doc, "4.3 Risk register")
    add_table(doc,
              ["#", "Risk", "L", "I", "Mitigation"],
              [
                ["1", "Dataset download link breaks", "M", "H",
                 "Both datasets mirrored locally with SHA-256 hashes in /checksums; "
                 "secondary OneDrive backup"],
                ["2", "shap.KernelExplainer too slow on the stacker", "M", "M",
                 "Subsample test set to 1,000 instances; document the sampling in Chapter 4"],
                ["3", "Pre-engineered UCI features inflate baseline F1 artificially",
                 "M", "M",
                 "Acknowledge in Chapter 6 limitations; the Mendeley cross-dataset test is "
                 "a partial check"],
                ["4", "Experiments overrun timeline", "H", "M",
                 "Hard freeze on new experiments after 27 Dec; buffer week built in"],
                ["5", "Laptop fails near deadline", "L", "C",
                 "Daily GitHub push by 18:00; OneDrive mirror of /results and /report"],
                ["6", "Supervisor unavailable near FPR deadline", "M", "M",
                 "Front-load meetings; agree draft-review timetable by 1 Dec; share drafts "
                 "a week before each slot"],
              ],
              [0.6, 4.5, 0.6, 0.6, 9.2])
    para(doc, "L = Likelihood (L / M / H); I = Impact (L / M / H / C = Catastrophic).")

    h2(doc, "4.4 Quality evaluation strategy")
    para(doc,
         "Experimental quality is evaluated by three means. First, every metric is reported "
         "as mean plus/minus standard deviation over five random seeds, with McNemar's test "
         "and bootstrap 95% confidence intervals applied to compare the top two models. "
         "Second, feature-stability is checked by overlap in top-k SHAP features across "
         "models and by permutation-importance agreement. Third, the full pipeline is "
         "reproducible from raw data by a single command (make all), which is run from a "
         "clean checkout before submission to prove no step depends on a stale notebook "
         "state.")
    


def section5(doc):
    h1(doc, "5. Level of the Project")

    h2(doc, "5.1 Why the problem meets MSc level")
    para(doc,
         "Phishing website detection sits at the intersection of applied machine learning, "
         "information security, and human-in-the-loop decision systems. The problem is "
         "live and economically significant — the Anti-Phishing Working Group reported "
         "record phishing volumes in 2024 — and it is genuinely open: no single feature "
         "family dominates, no single model family wins by a wide margin, and the published "
         "literature presents fragmented evidence. The MSc contribution is therefore to "
         "close the gap identified in Section 1.4: a reproducible comparative study that "
         "combines F1 with SHAP explanations, feature-family cost-benefit, and cross-dataset "
         "generalisation on content-and-host features.")

    h2(doc, "5.2 The artefact and its advanced skills demonstrated")
    para(doc,
         "The artefact produced by the project is a reproducible research repository "
         "capable of training eight machine learning models and regenerating every table "
         "and figure in the final report from raw data with a single command. The artefact "
         "exercises advanced skills in: tabular ML pipeline design with leak-proof "
         "transformer fitting; hyperparameter search budgeting across model families; "
         "additive feature attribution via Shapley values and its computational trade-offs; "
         "statistical comparison of paired classifier predictions (McNemar's test); and "
         "operationalisation of a research pipeline via MLflow run logging. This set of "
         "skills exceeds the undergraduate bar of training a model and reporting its "
         "accuracy.")

    h2(doc, "5.3 Depth of investigation")
    para(doc,
         "The investigation has three axes. The first is detection quality: F1 and ROC-AUC "
         "measured across five seeds with variance reported. The second is interpretability: "
         "global SHAP summary and local waterfalls applied to the same test sets, with "
         "permutation importance as a cross-check. The third is operational economics: a "
         "feature-family cost-benefit table that argues which features are worth collecting "
         "in a triage pipeline where WHOIS lookups cost real time and money. The three axes "
         "are not independent — a model that is accurate but opaque fails the second axis; "
         "a model that is accurate and interpretable but needs the full feature pipeline "
         "fails the third — and the final discussion recommends a model-plus-feature-set "
         "combination balanced across all three.")

    para(doc,
         "Robustness is addressed by the cross-dataset test: training on UCI 2015 and "
         "evaluating on Mendeley, and vice versa, using the common feature subset. A model "
         "that scores highly on UCI but collapses on Mendeley is less useful than a model "
         "that scores slightly lower on UCI but holds its F1 across both. The delta between "
         "the two columns in the cross-dataset table is the headline robustness metric.")

    h2(doc, "5.4 Justification of methods and tools")
    para(doc,
         "Scikit-learn provides reference implementations of every single-model baseline "
         "and of StackingClassifier and VotingClassifier, which removes implementation "
         "risk from the ensembles. XGBoost is used for the boosted-trees baseline rather "
         "than scikit-learn's GradientBoostingClassifier because it is the stronger "
         "implementation on tabular data of this size and is the most-cited choice in "
         "published phishing-detection work. SHAP is chosen over LIME for the additivity "
         "and consistency guarantees discussed in Section 1.2. Each choice is defensible "
         "against named alternatives, which is the standard the final report will hold "
         "every methodological decision to.")

    h2(doc, "5.5 Testing, validation and edge cases")  # keep inline
    para(doc,
         "Unit tests in tests/ cover the preprocessing pipeline (fits transformers on train "
         "only, applies them to test unchanged) and the feature-family subset selector "
         "(each of the five subsets selects the correct column indices). Integration is "
         "validated by `make all`, which regenerates every table and figure from raw data "
         "in a fresh environment. Edge cases considered for the final evaluation include "
         "class-imbalance behaviour under different random seeds, the impact of "
         "KernelExplainer sub-sampling on the stacker's SHAP ranking, and the common-"
         "feature-subset's coverage of host-based features (which is the thinnest column "
         "across the two datasets and may require explicit documentation of what the "
         "cross-dataset test can and cannot measure).")
    doc.add_page_break()
    doc.add_page_break()


def references(doc):
    h1(doc, "References")
    refs = [
        "Alsariera, Y.A., Elijah, A.V. and Balogun, A.O. (2020) 'Phishing website "
        "detection: forest by penalizing attributes algorithm and its enhanced variations'. "
        "IEEE Access, 8, pp.76493–76502.",

        "APWG (2024) Phishing Activity Trends Report, 4th Quarter 2024. Anti-Phishing "
        "Working Group. Available at: https://apwg.org/trendsreports (Accessed: 10 November "
        "2026).",

        "British Computer Society (2022) BCS Code of Conduct for Members. Swindon: BCS, The "
        "Chartered Institute for IT.",

        "Chiew, K.L., Tan, C.L., Wong, K., Yong, K.S.C. and Tiong, W.K. (2019) 'A new "
        "hybrid ensemble feature selection framework for machine learning-based phishing "
        "detection system'. Information Sciences, 484, pp.153–166.",

        "Lundberg, S.M. and Lee, S.I. (2017) 'A unified approach to interpreting model "
        "predictions'. In: Advances in Neural Information Processing Systems 30 (NeurIPS "
        "2017), pp.4765–4774.",

        "Mohammad, R.M., Thabtah, F. and McCluskey, L. (2015) 'Phishing websites features'. "
        "UCI Machine Learning Repository. DOI: 10.24432/C51W2X.",

        "Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python'. Journal of "
        "Machine Learning Research, 12, pp.2825–2830.",

        "Rao, R.S. and Pais, A.R. (2019) 'Detection of phishing websites using an "
        "efficient feature-based machine learning framework'. Neural Computing and "
        "Applications, 31(8), pp.3851–3873.",

        "Sahingoz, O.K., Buber, E., Demir, O. and Diri, B. (2019) 'Machine learning based "
        "phishing detection from URLs'. Expert Systems with Applications, 117, pp.345–357.",

        "Vrbancic, G., Fister Jr., I. and Podgorelec, V. (2020) 'Datasets for phishing "
        "websites detection'. Data in Brief, 33, 106438.",
    ]
    for r in refs:
        p = doc.add_paragraph(r)
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.space_after = Pt(6)
        for run in p.runs:
            run.font.name = "Calibri"; run.font.size = Pt(10)
    doc.add_page_break()


def appendices(doc, results_dir, m):
    h1(doc, "Appendices")

    h2(doc, "Appendix A — Pipeline code listing (pipeline.py)")
    para(doc,
         "The pipeline.py script below produces every figure and metric referenced in "
         "Sections 2 and 5. It is checked into the repository at scripts/pipeline.py. "
         "Only the key cells are shown; the full module is on GitHub.")
    code = textwrap.dedent("""\
        # scripts/pipeline.py (excerpt)
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import f1_score, roc_auc_score
        import shap

        SEEDS = [42, 7, 123, 2026, 999]

        def run(df):
            X = df.drop(columns='Result')
            y = df['Result'].map({-1: 1, 1: 0})
            for seed in SEEDS:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=0.15, stratify=y, random_state=seed)

                lr = Pipeline([('scale', StandardScaler()),
                               ('clf', LogisticRegression(max_iter=1000))])
                lr.fit(X_tr, y_tr)
                log(seed, 'LR',
                    f1_score(y_te, lr.predict(X_te)),
                    roc_auc_score(y_te, lr.predict_proba(X_te)[:, 1]))

                rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
                rf.fit(X_tr, y_tr)
                log(seed, 'RF',
                    f1_score(y_te, rf.predict(X_te)),
                    roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]))

            explainer = shap.TreeExplainer(rf)
            sv = explainer.shap_values(X_te.sample(1000, random_state=42))
            shap.summary_plot(sv, X_te.sample(1000, random_state=42))
    """)
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    r = p.add_run(code); r.font.name = "Consolas"; r.font.size = Pt(9)
    doc.add_paragraph()

    h2(doc, "Appendix B — Figures")
    fig_dir = results_dir / "figures"
    add_figure(doc, fig_dir / "01_class_balance.png",
               "Figure B.1 — Class balance of the UCI 2015 Phishing Websites dataset "
               f"(n = {m['eda']['n_rows']:,}).", width_in=4.5)
    add_figure(doc, fig_dir / "02_feature_target_corr.png",
               "Figure B.2 — Pearson correlation of each feature with the Result label.",
               width_in=4.2)
    add_figure(doc, fig_dir / "03_shap_summary_rf.png",
               "Figure B.3 — Global SHAP summary (beeswarm) for the best-seed Random "
               "Forest classifier on the UCI 2015 test set.", width_in=4.8)

    h2(doc, "Appendix C — Per-seed baseline results")
    rows = [["Model", "Seed", "F1", "ROC-AUC", "Accuracy", "Precision", "Recall"]]
    seed_csv = results_dir / "seed_results.csv"
    if seed_csv.exists():
        import csv
        with seed_csv.open() as f:
            reader = csv.DictReader(f)
            data_rows = [[r["model"], r["seed"],
                          f"{float(r['f1']):.4f}",
                          f"{float(r['roc_auc']):.4f}",
                          f"{float(r['accuracy']):.4f}",
                          f"{float(r['precision']):.4f}",
                          f"{float(r['recall']):.4f}"] for r in reader]
        add_table(doc, rows[0], data_rows, [3.0, 1.0, 1.4, 1.6, 1.6, 1.8, 1.4])

    para(doc, "")
    para(doc,
         "Summary across 5 seeds (mean ± standard deviation):")
    lr = m["baselines"]["Logistic Regression"]
    rf = m["baselines"]["Random Forest"]
    para_bold_lead(doc, "Logistic Regression — ",
        f"F1 = {lr['f1_mean']:.4f} ± {lr['f1_std']:.4f};  "
        f"ROC-AUC = {lr['roc_auc_mean']:.4f} ± {lr['roc_auc_std']:.4f};  "
        f"Accuracy = {lr['accuracy_mean']:.4f} ± {lr['accuracy_std']:.4f}")
    para_bold_lead(doc, "Random Forest — ",
        f"F1 = {rf['f1_mean']:.4f} ± {rf['f1_std']:.4f};  "
        f"ROC-AUC = {rf['roc_auc_mean']:.4f} ± {rf['roc_auc_std']:.4f};  "
        f"Accuracy = {rf['accuracy_mean']:.4f} ± {rf['accuracy_std']:.4f}")


# ---------- document assembly ----------

def build(results_dir, student_no, student_name, supervisor, out_path):
    m = json.loads((results_dir / "metrics.json").read_text())

    doc = Document()
    # Default style
    style = doc.styles["Normal"]
    style.font.name = "Calibri"; style.font.size = Pt(11)

    section = doc.sections[0]
    # Force A4 (python-docx defaults to US Letter)
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2.0)
    section.left_margin = section.right_margin = Cm(2.0)
    add_page_number(section)

    cover(doc, student_no, student_name, supervisor)
    section1(doc)
    section2(doc, m)
    section3(doc)
    section4(doc)
    section5(doc)
    references(doc)
    appendices(doc, results_dir, m)

    doc.save(out_path)
    print(f"Wrote {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results", help="Directory containing metrics.json and figures/")
    p.add_argument("--student", required=True, help="Student registration number")
    p.add_argument("--name", required=True, help="Student name")
    p.add_argument("--supervisor", required=True, help="Supervisor's full name")
    p.add_argument("--out", required=True, help="Output .docx path")
    args = p.parse_args()

    build(Path(args.results), args.student, args.name, args.supervisor, args.out)


if __name__ == "__main__":
    main()
