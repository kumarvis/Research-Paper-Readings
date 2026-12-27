# Paper-Grounded Exercise Catalogue: ML, Deep Learning, Generative AI, and Computer Vision

**Prepared for:** Kumar Vishal  
**Date:** 10 November 2026  
**Status:** Exercise ideas for exploration; deliberately unranked. No execution schedule or prioritization has been chosen.  
**Collection:** 21 exercises across four broad areas, including the BERT + Deep SVDD recommendation.

## Purpose and Selection Criteria

The working approach is:

**Understand a published mechanism → reproduce a manageable part using existing models/libraries → extend or tweak one factor → evaluate what changes.**

This catalogue expands beyond the previous nine-project list. It includes classical ML, structured-data deep learning, vision, retrieval/language representations, and generative/multimodal models. It does not narrow the career direction to one example or require attention implementations from scratch.

The requested window is approximately November 2016–November 2026. The selected papers were published in 2017–2023, all inside that window. Each has an identifiable publication in an established conference or journal: NeurIPS, ICML, ICLR, CVPR, ICCV, ECCV, ACL-family conferences, SIGIR, IJCAI, or the International Journal of Forecasting.

**Evidence standard:** Publication venue and the paper's documented contribution are the inclusion basis. This is not a verified citation-count ranking, claim that every method is currently state of the art, or claim that every method is deployed commercially. Business examples below explain plausible relevance; they are not evidence of a named company's production deployment. Important recent research may be added later without replacing these foundations.

## How to Read the Exercises

- **Mini reproduction:** A bounded reproduction of a mechanism, ablation, or evaluation, not necessarily the original benchmark result.
- **Extension / tweak:** Our proposed investigation, not a claim made by the authors.
- **Research question:** The question the comparison should answer.
- **What you learn:** The architectural, objective, or modeling insight.
- **Evaluation / deliverable:** Evidence needed beyond simply running a model.
- **Scope / validity note:** What the experiment cannot establish or must control.

Reuse pretrained backbones, attention blocks, official code, and established libraries. Understand the full picture before coding. Select one exercise later and expand only that one into detailed readings, questions, implementation tasks, and a stopping criterion. The six-hour weekly budget remains relevant, but this catalogue makes no runtime or completion-time promises.

## Catalogue Index — Categories, Not Priority Order

| ID | Area | Paper / method | Venue / year | Example business connection |
| --- | --- | --- | --- | --- |
| 01 | Tabular ML | LightGBM | NeurIPS 2017 | Large-scale classification and risk scoring |
| 02 | Tabular ML | CatBoost | NeurIPS 2018 | Categorical customer/product data |
| 03 | Forecasting | Temporal Fusion Transformer | International Journal of Forecasting 2021 | Demand, capacity, sensor forecasting |
| 04 | Recommendation | DeepFM | IJCAI 2017 | Click prediction and ranking |
| 05 | Uncertainty | Adaptive prediction sets | NeurIPS 2020 | Routing ambiguous decisions for review |
| 06 | Vision anomaly detection | PatchCore | CVPR 2022 | Industrial visual inspection |
| 07 | Vision self-supervision | CutPaste | CVPR 2021 | Learning from defect-free images |
| 08 | Visual representations | DINO | ICCV 2021 | Similarity search and visual transfer |
| 09 | Segmentation | Segment Anything | ICCV 2023 | Interactive annotation and segmentation |
| 10 | Object detection | DETR | ECCV 2020 | Inspection and scene understanding |
| 11 | Text representations | Sentence-BERT | EMNLP-IJCNLP 2019 | Semantic search and duplicate detection |
| 12 | Self-supervised text | SimCSE | EMNLP 2021 | Learning domain embeddings |
| 13 | Retrieval architecture | ColBERT | SIGIR 2020 | Fine-grained document search |
| 14 | Retrieval + generation | RAG | NeurIPS 2020 | Knowledge-grounded answering |
| 15 | Evidence fusion | Fusion-in-Decoder | EACL 2021 | Multi-document answering |
| 16 | Model adaptation | LoRA | ICLR 2022 | Specializing pretrained models |
| 17 | Preference learning | DPO | NeurIPS 2023 | Adapting response behavior |
| 18 | Image generation | DDPM | NeurIPS 2020 | Investigating synthetic imagery |
| 19 | Conditional generation | ControlNet | ICCV 2023 | Structure-controlled visual generation |
| 20 | Vision-language modeling | BLIP-2 | ICML 2023 | Visual question answering and captioning |
| 21 | One-class text learning | BERT + Deep SVDD-inspired adaptation | BERT: NAACL 2019; Deep SVDD: ICML 2018 | Out-of-scope intent/document detection |

# A. Machine Learning and Structured-Data Deep Learning

## 01. Investigate Efficient Boosting without Losing Predictive Quality

**Paper / publication:** [LightGBM: A Highly Efficient Gradient Boosting Decision Tree — NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).

**Business connection:** Learning from large structured datasets where retraining cost and predictive quality both matter.

**Mini reproduction:** Use LightGBM on a public tabular classification dataset. Compare gradient-based one-side sampling (GOSS), one of the paper's mechanisms, against conventional sampling/training settings through library configuration.

**Extension / tweak:** Introduce a predefined class-imbalance condition and examine whether the speed–quality relationship changes. Do not change the test distribution merely to improve the reported score.

**Research question:** Does gradient-based sampling retain the difficult or rare examples needed for good prediction under a constrained training budget?

**What you learn:** Boosting gradients, sampling assumptions, quality–compute tradeoffs, and how to investigate an algorithmic component through existing software.

**Evaluation / deliverable:** Predictive quality, minority-class recall, training time, and a documented parameter-controlled comparison.

**Scope / validity note:** Verify the current library options before implementation. Changing sampling does not reproduce the whole paper, which also introduces exclusive feature bundling. Match model capacity and report the actual training budgets.

## 02. Test Categorical Learning under Leakage-Resistant Evaluation

**Paper / publication:** [CatBoost: unbiased boosting with categorical features — NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html).

**Business connection:** Customer, merchant, product, and service datasets with categorical variables and changing category frequencies.

**Mini reproduction:** Train CatBoost with native categorical handling and compare supported ordered/plain boosting settings on a bounded public dataset.

**Extension / tweak:** Test a controlled unseen/rare-category scenario using group or chronological splits appropriate to the task.

**Research question:** How much do categorical encoding and training procedures matter when the evaluation prevents entity or time leakage?

**What you learn:** Target-statistic leakage, ordered learning, category handling, and the interaction between modeling assumptions and data partitions.

**Evaluation / deliverable:** Log loss, discrimination, rare/unseen-category results, and a comparison of random versus deployment-relevant splits.

**Scope / validity note:** Use train-only encodings for comparison baselines. CatBoost's internal ordering is not a substitute for chronological evaluation when future information must be excluded. Isolate encoding and boosting changes in separate comparisons.

## 03. Adapt a Temporal Fusion Transformer for Multi-Horizon Forecasting

**Paper / publication:** [Temporal Fusion Transformers for interpretable multi-horizon time series forecasting — International Journal of Forecasting, 2021](https://doi.org/10.1016/j.ijforecast.2021.03.012).

**Business connection:** Forecasting demand, workloads, capacity, or sensor measurements with static and time-varying inputs.

**Mini reproduction:** Use an existing TFT implementation on a small public multiseries dataset. Preserve the distinction between static variables, observed-past inputs, and genuinely known-future inputs.

**Extension / tweak:** Disable or replace variable-selection gating while preserving the other components and training setup.

**Research question:** Does learned variable selection improve forecasting robustness when inputs include redundant or noisy signals?

**What you learn:** Hybrid recurrent/attention architectures, quantile objectives, gating, multi-horizon prediction, and feature availability.

**Evaluation / deliverable:** Quantile loss, point-forecast error, interval coverage, and results across forecast horizons using rolling-origin evaluation.

**Scope / validity note:** Include a seasonal-naive baseline. Avoid future leakage. Variable-selection weights and attention visualizations are model diagnostics, not proof of causal importance.

## 04. Reproduce Low- and High-Order Feature Interactions in DeepFM

**Paper / publication:** [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction — IJCAI 2017](https://www.ijcai.org/proceedings/2017/239).

**Business connection:** Recommendation, response propensity, and click-through prediction with sparse categorical features.

**Mini reproduction:** Use embedding modules and a standard MLP to assemble a small DeepFM: a factorization-machine branch and a deep branch sharing input embeddings.

**Extension / tweak:** Compare shared embeddings with separate embeddings for the two branches. Retain FM-only and MLP-only baselines.

**Research question:** Does sharing representations between interaction branches help learning, or do the branches benefit from different feature spaces?

**What you learn:** Interaction modeling, embedding sharing, joint objectives, architectural ablations, and parameter-count tradeoffs.

**Evaluation / deliverable:** Log loss, AUROC, trainable parameters, and validation curves on a time/group-aware split where appropriate.

**Scope / validity note:** CTR accuracy is not online recommendation uplift. Shared versus separate embeddings changes capacity; document the parameter difference rather than attributing every change to sharing alone.

## 05. Add Prediction Sets to an Existing Classifier

**Paper / publication:** [Classification with Valid and Adaptive Coverage — NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/hash/244edd7e85dc81602b7615cd705545f5-Abstract.html).

**Business connection:** Returning several plausible categories or routing uncertain cases to review instead of forcing a single answer.

**Mini reproduction:** Apply split-conformal adaptive prediction sets to a trained multiclass model using a separate calibration partition.

**Extension / tweak:** Examine how temperature calibration or a deliberately shifted test distribution affects set size and coverage. Fit temperature on data separate from the conformal calibration split.

**Research question:** Can the system maintain useful coverage while returning sufficiently small prediction sets for practical decisions?

**What you learn:** Calibration, uncertainty sets, coverage–efficiency tradeoffs, and the distinction between probability confidence and statistical coverage.

**Evaluation / deliverable:** Empirical coverage, average set size, singleton rate, and subgroup/shift diagnostics.

**Scope / validity note:** Standard guarantees concern marginal coverage under the required exchangeability assumptions. They do not automatically provide per-class, per-person, or shifted-distribution coverage. This is a decision-layer exercise rather than a backbone-architecture change.

# B. Computer Vision and Visual Representation Learning

## 06. Adapt PatchCore's Memory Bank for Industrial Anomaly Detection

**Paper / publication:** [Towards Total Recall in Industrial Anomaly Detection — CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html).

**Business connection:** Inspecting manufactured items when defect-free examples are easier to collect than all possible defect types.

**Mini reproduction:** Use an existing pretrained CNN and PatchCore implementation on one public industrial-inspection category. Build the normal patch-feature memory bank and nearest-neighbor scoring.

**Extension / tweak:** Compare a representative coreset with a random subset at the same memory budget.

**Research question:** Does representative memory selection preserve rare normal appearances better than random sampling?

**What you learn:** Patch representations, nonparametric model adaptation, coreset selection, and local-to-image score aggregation.

**Evaluation / deliverable:** Image-level detection, localization metrics when masks exist, memory usage, and inference latency.

**Scope / validity note:** Fit memory banks on training-normal images only. A public industrial benchmark is not evidence of performance on wafer nuisance crops.

## 07. Learn from Synthetic Defects with CutPaste

**Paper / publication:** [CutPaste: Self-Supervised Learning for Anomaly Detection and Localization — CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/html/Li_CutPaste_Self-Supervised_Learning_for_Anomaly_Detection_and_Localization_CVPR_2021_paper.html).

**Business connection:** Adapting visual features when real defect labels are scarce.

**Mini reproduction:** Use an existing image backbone and reproduce the normal-versus-CutPaste pretext task, then fit the paper-inspired normal-feature scoring stage.

**Extension / tweak:** Compare synthetic defect sizes or locations while holding backbone and training budget fixed.

**Research question:** Do synthetic anomalies teach useful defect sensitivity, or mainly teach shortcuts specific to the augmentation?

**What you learn:** Pretext-task design, synthetic supervision, representation transfer, and the gap between augmentation accuracy and real anomaly detection.

**Evaluation / deliverable:** Held-out real-defect detection, synthetic-task accuracy, and failure cases under visually subtle defects.

**Scope / validity note:** Do not select the augmentation solely on final-test defects. Strong classification of pasted artifacts does not establish industrial usefulness.

## 08. Investigate Which DINO Representations Transfer Best

**Paper / publication:** [Emerging Properties in Self-Supervised Vision Transformers — ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper.html).

**Business connection:** Image similarity, grouping, and low-label classification using pretrained visual representations.

**Mini reproduction:** Use a released DINO checkpoint and reproduce a small frozen-feature k-nearest-neighbor evaluation. Study the teacher–student self-distillation mechanism before using the features.

**Extension / tweak:** Compare the class token, mean patch tokens, and selected intermediate-layer features with the same downstream evaluation.

**Research question:** Which representation level best preserves the distinctions needed by the target task?

**What you learn:** Self-supervised pretraining, token readouts, layer-wise representations, and nonparametric evaluation.

**Evaluation / deliverable:** kNN/probe accuracy or retrieval Recall@k, domain-specific error groups, and feature-extraction costs.

**Scope / validity note:** This reproduces an evaluation mechanism, not DINO pretraining. Avoid changing DINO to DINOv2 without recording that the backbone and training history changed. Attention maps are not definitive causal explanations.

## 09. Specialize Segment Anything through Its Decoder

**Paper / publication:** [Segment Anything — ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Kirillov_Segment_Anything_ICCV_2023_paper.html).

**Business connection:** Interactive annotation and segmentation on a domain that differs from general photographic images.

**Mini reproduction:** Run released SAM with a fixed point/box prompt protocol on a small public labeled domain dataset.

**Extension / tweak:** Freeze the image encoder and adapt the mask decoder; compare with the unadapted model using identical prompts.

**Research question:** Can decoder adaptation improve domain masks without retraining the expensive image encoder?

**What you learn:** Prompt encoders, image embeddings, mask decoders, selective fine-tuning, and conditioning.

**Evaluation / deliverable:** IoU/Dice, boundary errors, prompt sensitivity, and annotation/intervention counts.

**Scope / validity note:** Specify how prompts are obtained. Ground-truth-derived boxes are oracle prompts, not automatic deployment inputs. Keep prompt quality matched across conditions.

## 10. Modify DETR's Object-Query Capacity

**Paper / publication:** [End-to-End Object Detection with Transformers — ECCV 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/832_ECCV_2020_paper.php).

**Business connection:** Detecting objects or components where object count and scene density vary.

**Mini reproduction:** Adapt an existing pretrained DETR to a small labeled dataset. Understand learned object queries and bipartite-matching loss using the existing implementation.

**Extension / tweak:** Change the number of object queries, documenting how new query embeddings are initialized and how the same decoder is reused.

**Research question:** How does query capacity affect recall in dense scenes versus false positives in sparse scenes?

**What you learn:** Set prediction, matching losses, decoder queries, and architectural capacity.

**Evaluation / deliverable:** Detection AP/recall broken down by object count and size, plus runtime.

**Scope / validity note:** Use sufficient matched adaptation budgets; poor convergence should not be interpreted as an architectural limitation. Detector adaptation is not full DETR pretraining reproduction.

# C. Language Representations, Retrieval, and Evidence Fusion

## 11. Reproduce Sentence-BERT's Siamese Adaptation

**Paper / publication:** [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks — EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1410/).

**Business connection:** Duplicate-ticket detection, semantic search, and document grouping.

**Mini reproduction:** Start with a pretrained encoder and use a supported paired-sentence objective to train a small SBERT-style model.

**Extension / tweak:** Compare mean pooling with a learned attention-pooling head while keeping the encoder initialization and training examples fixed.

**Research question:** Does a trainable pooling mechanism improve sentence representations beyond a simple pooled readout?

**What you learn:** Siamese weight sharing, sentence-level objectives, pooling, and representation evaluation.

**Evaluation / deliverable:** Semantic similarity correlation or retrieval Recall@k, parameter counts, and latency.

**Scope / validity note:** A pretrained BERT class token is not automatically an optimized sentence embedding. Use matched training and avoid duplicates across partitions.

## 12. Reproduce SimCSE's Dropout-Based Contrastive Learning

**Paper / publication:** [SimCSE: Simple Contrastive Learning of Sentence Embeddings — EMNLP 2021](https://aclanthology.org/2021.emnlp-main.552/).

**Business connection:** Domain embeddings when unlabeled text is available but semantic-pair labels are scarce.

**Mini reproduction:** Adapt an existing encoder with dropout-generated positive views and an in-batch contrastive objective.

**Extension / tweak:** Compare dropout strengths under the same batch size and training-token budget.

**Research question:** How does view diversity affect useful invariance versus lost information or collapsed representations?

**What you learn:** Contrastive objectives, stochastic views, temperature, false negatives, and embedding geometry.

**Evaluation / deliverable:** Held-out similarity/retrieval results, embedding variance, and domain error examples.

**Scope / validity note:** Batch size affects the negative set, so do not change it accidentally. Adding labeled negative pairs changes the supervision regime and should be a separate experiment.

## 13. Build a ColBERT-Style Late-Interaction Retriever

**Paper / publication:** [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT — SIGIR 2020](https://arxiv.org/abs/2004.12832).

**Business connection:** Search where matching individual terms or short phrases matters beyond overall document similarity.

**Mini reproduction:** Use a pretrained retrieval checkpoint or a small adaptation to reproduce token-level embeddings and MaxSim-style late-interaction scoring on a bounded corpus.

**Extension / tweak:** Prune document tokens by a predeclared strategy and compare with a random token subset at the same storage budget.

**Research question:** How much token-level information can be removed before ranking quality deteriorates?

**What you learn:** Single-vector versus multi-vector retrieval, late interaction, token compression, and index tradeoffs.

**Evaluation / deliverable:** MRR/nDCG, Recall@k, index size, and query latency.

**Scope / validity note:** Running a checkpoint reproduces a scoring/evaluation mechanism, not original training. Keep the corpus, relevance judgments, and retrieval candidate pool fixed.

## 14. Investigate Document-Level Marginalization in RAG

**Paper / publication:** [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks — NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf).

**Business connection:** Answering questions using external knowledge that can be updated independently of the model.

**Mini reproduction:** Use a small pretrained encoder–decoder and a fixed retriever to reproduce a RAG-Sequence-style document-mixture objective on a small QA subset. Reuse existing model/training components.

**Extension / tweak:** Compare fixed uniform document weights with retriever-derived document weights, holding retrieved passages fixed.

**Research question:** Does modeling uncertainty about which document supports an answer improve over assigning equal evidence weight?

**What you learn:** Latent-document modeling, sequence likelihoods, retrieval scores, and generator conditioning.

**Evaluation / deliverable:** Answer exact match/F1, sensitivity to irrelevant passages, retrieval recall, and runtime.

**Scope / validity note:** A retrieve-and-concatenate chatbot is not a reproduction of the original marginalization objective. A frozen retriever is a documented simplification; no claim of full joint-training reproduction is made.

## 15. Reproduce Fusion-in-Decoder Evidence Aggregation

**Paper / publication:** [Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering — EACL 2021](https://aclanthology.org/2021.eacl-main.74/).

**Business connection:** Answers that depend on combining multiple retrieved documents rather than one passage.

**Mini reproduction:** Use a small T5-style encoder–decoder to encode question–passage pairs separately and let the decoder attend across the combined encoder outputs.

**Extension / tweak:** Compare a small set of passage counts while adding controlled distractors. Keep the per-passage token policy explicit.

**Research question:** When does more retrieved evidence improve answering, and when does noise outweigh the benefit?

**What you learn:** Encoder-versus-decoder fusion, cross-attention, evidence aggregation, and context-budget tradeoffs.

**Evaluation / deliverable:** Answer quality versus passage count, distractor robustness, memory usage, and inference cost.

**Scope / validity note:** More passages usually mean more total tokens/compute. Report that intentional change instead of treating passage count as a cost-free architectural improvement.

# D. Generative AI, Model Adaptation, and Multimodal Learning

## 16. Investigate Where LoRA Capacity Should Be Placed

**Paper / publication:** [LoRA: Low-Rank Adaptation of Large Language Models — ICLR 2022](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/).

**Business connection:** Specializing pretrained language models for a task without separately fine-tuning every base parameter.

**Mini reproduction:** Adapt a small pretrained model with an existing LoRA implementation on a bounded text task.

**Extension / tweak:** Compare LoRA on attention projections versus attention plus feed-forward projections. Use both recorded parameter budgets and, where possible, a matched-trainable-parameter comparison.

**Research question:** Does the location of adaptation capacity matter beyond the total number of trainable parameters?

**What you learn:** Low-rank updates, transformer submodules, parameter-efficient training, and capacity allocation.

**Evaluation / deliverable:** Held-out task results, trainable parameters, peak memory, and regression checks.

**Scope / validity note:** No model size or GPU is fixed here. More target modules can add capacity; separate that effect from placement. Quantization is optional and would introduce another experimental factor.

## 17. Compare Preference Learning with Positive-Only Supervision

**Paper / publication:** [Direct Preference Optimization: Your Language Model is Secretly a Reward Model — NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html).

**Business connection:** Steering style, helpfulness, or task-specific behavior using chosen/rejected response pairs.

**Mini reproduction:** Apply DPO to a small instruction model using an existing trainer and a modest preference dataset.

**Extension / tweak:** Compare against supervised training on only the chosen responses from the same pairs.

**Research question:** What does the preference objective contribute beyond exposure to desirable answers?

**What you learn:** Reference policies, log-probability ratios, behavioral objectives, and preference evaluation.

**Evaluation / deliverable:** Held-out preference judgments, task success, response-length statistics, and capability regressions.

**Scope / validity note:** Start from the same checkpoint and document training-budget differences. A judge's preference is not proof of factual correctness; state the judging protocol.

## 18. Reproduce a Small Diffusion Denoiser and Test Its Conditioning

**Paper / publication:** [Denoising Diffusion Probabilistic Models — NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html).

**Business connection:** Understanding synthetic-image generation before considering augmentation or data-scarcity applications.

**Mini reproduction:** Use an existing small U-Net and noise scheduler to train a low-resolution DDPM on a simple public image dataset.

**Extension / tweak:** Add class conditioning using an embedding interface and compare class consistency/diversity with an unconditional baseline.

**Research question:** Can conditioning control generated content without reducing diversity to a few memorized examples?

**What you learn:** Noise-prediction objectives, timestep embeddings, reverse sampling, and conditional model interfaces.

**Evaluation / deliverable:** Sample grids, conditioning consistency, memorization/nearest-neighbor checks, and quantitative quality/diversity measures appropriate to sample size.

**Scope / validity note:** This is a small denoising-mechanism reproduction, not a high-resolution text-to-image training project. Attractive synthetic images do not establish downstream business benefit; that would need a separate held-out augmentation study.

## 19. Adapt ControlNet for a New Spatial Condition

**Paper / publication:** [Adding Conditional Control to Text-to-Image Diffusion Models — ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html).

**Business connection:** Image generation constrained by edges, layouts, or another spatial specification.

**Mini reproduction:** Use a released diffusion model and ControlNet implementation to reproduce one supported conditioning path and understand the zero-initialized residual connections.

**Extension / tweak:** Adapt a small control branch to one new, bounded spatial condition, or compare clean versus noisy conditions. Choose one extension, not both initially.

**Research question:** How robustly can a pretrained generator follow a condition that is sparse, noisy, or domain-specific?

**What you learn:** Frozen-backbone extension, residual conditioning, zero initialization, and control-strength tradeoffs.

**Evaluation / deliverable:** Condition adherence, image quality/diversity, prompt adherence, and controlled failure examples.

**Scope / validity note:** A genuinely new control type requires suitable paired training data; inference with a released checkpoint alone does not reproduce control-branch training. This can be a larger exercise despite reusing the base model.

## 20. Build a BLIP-2-Inspired Visual-to-Language Connector

**Paper / publication:** [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models — ICML 2023](https://proceedings.mlr.press/v202/li23q.html).

**Business connection:** Captioning or question answering over images while reusing existing vision and language models.

**Mini reproduction:** Use pretrained frozen encoders and existing cross-attention layers to train a small learned-query connector for one narrow visual-language task.

**Extension / tweak:** Compare learned query tokens with a simple pooled/projected visual interface at the same output-token budget.

**Research question:** Does a learned query bottleneck preserve more task-relevant visual information than a simple readout?

**What you learn:** Modality alignment, querying transformers, cross-attention, and interface capacity.

**Evaluation / deliverable:** Task quality, visual dependence under shuffled-image controls, token budget, and runtime/memory.

**Scope / validity note:** BLIP-2 uses staged training; our connector experiment reproduces selected mechanisms, not the full pretraining pipeline. Keep gradients through a frozen language model when training its input connector.

# E. Retained User Recommendation: One-Class Representation Learning

## 21. Extend BERT for One-Class Learning with Deep SVDD

**Papers / publications:** [BERT — NAACL 2019](https://aclanthology.org/N19-1423/) and [Deep One-Class Classification — ICML 2018](https://proceedings.mlr.press/v80/ruff18a.html). [Deep SVDD authors' code](https://github.com/lukasruff/Deep-SVDD-PyTorch).

**Business connection:** Detecting out-of-scope intents/documents when the accepted distribution is better characterized than all possible unwanted inputs.

**Mini reproduction:** Establish frozen BERT embedding baselines using distance-to-center and One-Class SVM. Then investigate a compact projection and/or limited encoder adaptation with a specified Deep SVDD-inspired objective.

**Extension / tweak:** Compare one center with multiple accepted-class prototypes, initially on frozen features to isolate the decision geometry.

**Research question:** Can representation adaptation or multiple accepted-class prototypes improve out-of-class rejection without discarding valid but unusual inputs?

**What you learn:** One-class objectives, pooling, center initialization, representation geometry, non-collapse constraints, and normal-class diversity.

**Evaluation / deliverable:** Detection AUROC/PR metrics, accepted-class false rejection at a separately calibrated threshold, score distributions, and embedding-variance diagnostics.

**Scope / validity note:** BERT's biases, normalization, and residuals differ from original Deep SVDD assumptions. A frozen encoder does not prevent a trainable head from collapsing. Specify and justify controls; lower compactness loss alone is insufficient. Multiple prototypes describe different modes within the accepted distribution. This is a cross-paper extension, not a published BERT–Deep SVDD result claimed from the references.

## Shared Experimental Questions

For whichever exercise is selected later, answer:

1. What exact published mechanism am I reproducing?
2. Which components are reused, frozen, trained, or replaced?
3. What is the simplest credible baseline?
4. What one change am I investigating, and why might it help or hurt?
5. What data, objective, initialization, and compute factors must remain fixed?
6. Which metric tests the hypothesis, and which metric reflects practical usefulness?
7. What shortcut, leakage, collapse, or evaluation artifact could produce misleading success?
8. What result would justify continuing, revising, or ending this investigation?

## Standard Deliverable for a Selected Exercise

- An architecture/mechanism diagram and concise explanation.
- Targeted paper reading notes; no requirement to read every referenced paper now.
- A working mini reproduction using existing components.
- One predeclared extension/ablation with appropriate controls.
- Reproducible configuration, data partitions, experiment log, and run results.
- Error analysis, limitations, and one justified next question.

Where practical, repeat the decisive comparison across seeds. Do not make statistical claims from one run. Keep validation/calibration separate from final testing and avoid train/test duplicate leakage. Public data should be selected and checked when an exercise is expanded; datasets and cloud configurations have not been chosen here.

## Assessment Without Prioritization

Venue is a useful filter for selecting readable reference work, not a guarantee that a method suits the user's task. Some high-impact ideas produce compact exercises (pooling, adapters, memory selection); others have large data/compute requirements even with pretrained backbones (multimodal alignment, diffusion controls).

This collection intentionally mixes architecture, objectives, representation readouts, algorithmic decisions, and uncertainty. Not every useful research exercise requires changing the backbone. A controlled decision-layer experiment can establish whether an architectural change is worthwhile.

No exercise is ranked, selected, or scheduled in this document. Later prioritization can consider interest, prerequisite gaps, available data, cloud cost, and the quality of a useful result achievable within the six-hour weekly budget.

## Continuation Prompt

> Use this unranked catalogue as the candidate pool. My preferred method is to understand a model, reuse existing components, reproduce a small meaningful mechanism, then extend it. Do not narrow the catalogue to a single example or reinstate a low-level from-scratch curriculum. When I am ready, help prioritize exercises using my interests, data, compute, and available time. Expand only the selected exercise into detailed readings, questions, coding tasks, controls, and completion criteria.

## Offline Use

The Markdown file includes the full exercise descriptions. Papers, libraries, weights, and datasets are linked rather than embedded. Download selected resources before offline work. Some repeated topics from the earlier nine-exercise collection are retained because they meet this catalogue's publication criterion; this file is a separate expanded reference, not a replacement of the earlier file's history.
