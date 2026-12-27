# Language, Generative, and Multimodal Model Research Exercises

**For:** Kumar Vishal  
**Prepared:** 10 November 2026  
**Collection:** 24 unranked exercises  
**Working approach:** Understand → reuse existing components → reproduce a meaningful mechanism → extend one factor → evaluate.

## Purpose and Scope

This catalogue focuses on language models, vision-language models, multimodal architectures, generative objectives, and relevant representation/decision methods. It is deliberately not restricted to models that generate outputs: contrastive learning, latent prediction, retrieval, and one-class adaptation are included when they offer meaningful model-design investigations.

Your preferred implementation level is to reuse pretrained models, PyTorch modules, attention blocks, and established trainers. You understand the basic transformer mechanism and do not want a compulsory attention-from-scratch curriculum. Read/watch for the overall picture first, then implement the component or objective under investigation.

**VLM** means vision-language model. **vLLM** is a serving engine. Both are represented here, but the vLLM exercise is explicitly about systems rather than learning a new model capability.

These are candidate exercises, not a schedule, ranking, or commitment to complete all 24. Select one later and expand only that one. Your six-hour weekly budget remains relevant, but task duration and compute must be established through a scoped pilot.

## Selection Criteria and Evidence

The requested ten-year window is approximately November 2016–November 2026. The peer-reviewed references selected here were published in 2018–2024, inside that window. Verified publication venues include ACL, EACL, EMNLP, NAACL, ICLR, ICML, NeurIPS, CVPR, ICCV, ECCV, SIGIR, and SOSP.

The main evidence for inclusion is the identifiable publication and its relevant mechanism. This is not a citation-count ranking or a claim that every method is currently state of the art or commercially deployed. Business connections below are plausible applications, not asserted deployment case studies.

**Explicit exception:** CLM/Laya is retained because you specifically requested it as an architectural example. Its repository/model card is a project reference; no peer-reviewed venue or independently verified adoption/popularity is asserted. It is labeled separately rather than being passed off as equivalent publication evidence.

“Mini reproduction” may mean a mechanism, downstream adaptation, or evaluation reproduction. Running a released checkpoint is not original training reproduction. Proposed extensions are our experimental ideas, not results established by the cited authors.

## Continuity with the Earlier Nine Exercises

The earlier relevant ideas are retained, rather than silently replaced:

| Earlier exercise | Retained here |
| --- | --- |
| CLM/Laya candidate-selection architecture | 19 |
| SimCSE embeddings | 20 |
| Prefix tuning | 01 |
| Mini-LLaVA | 09 |
| BLIP-2 query connector | 10 |
| I-JEPA | 21 |
| DPO | 04 |
| Medusa heads | 16 |
| BERT + Deep SVDD | 22 |

New entries expand the selection around them. The prior nine-exercise and broad ML/CV catalogues remain separate reference documents.

## Index — Grouped by Topic, Not Priority

| ID | Exercise | Publication / evidence |
| --- | --- | --- |
| 01 | Prefix tuning: adapt a frozen language model | ACL 2021 |
| 02 | LoRA: change where adaptation capacity is placed | ICLR 2022 |
| 03 | QLoRA: retain adaptation quality with a quantized backbone | NeurIPS 2023 |
| 04 | DPO: learn from preferred and rejected responses | NeurIPS 2023 |
| 05 | MiniLLM: investigate a distillation objective | ICLR 2024 |
| 06 | RAG: model uncertainty over supporting documents | NeurIPS 2020 |
| 07 | Fusion-in-Decoder: combine multiple passages | EACL 2021 |
| 08 | Self-RAG: teach retrieval and critique decisions | ICLR 2024 |
| 09 | Mini-LLaVA: connect vision to a language model | NeurIPS 2023 |
| 10 | BLIP-2: learn a compact visual query interface | ICML 2023 |
| 11 | Flamingo: add visual cross-attention inside a language model | NeurIPS 2022 |
| 12 | Donut: generate structured fields directly from a document image | ECCV 2022 |
| 13 | Whisper: adapt a speech-to-text encoder-decoder | ICML 2023 |
| 14 | DDPM: add conditioning to an existing denoising model | NeurIPS 2020 |
| 15 | ControlNet: extend a generator with spatial conditioning | ICCV 2023 |
| 16 | Medusa: add multiple future-token prediction heads | ICML 2024 |
| 17 | Speculative decoding: combine a draft and target language model | ICML 2023 |
| 18 | vLLM/PagedAttention: investigate serving a generative model | SOSP 2023 |
| 19 | CLM/Laya-inspired decision architectures | User-retained exploratory references; no peer-reviewed venue asserted here |
| 20 | SimCSE: learn useful embeddings from unlabeled text | EMNLP 2021 |
| 21 | I-JEPA: predict latent image representations | CVPR 2023 |
| 22 | BERT + Deep SVDD: adapt representations for one accepted class | BERT: NAACL 2019; Deep SVDD: ICML 2018 |
| 23 | CLIP: align visual and textual representations | ICML 2021 |
| 24 | ColBERT: retain token-level information for retrieval | SIGIR 2020 |

# A. Generative Models, Adaptation, Multimodal Interfaces, and Inference

## 01. Prefix tuning: adapt a frozen language model

**Paper / reference:** [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://aclanthology.org/2021.acl-long.353/).

**Publication / evidence:** ACL 2021.

**Business connection:** Task-specific generation without maintaining a fully fine-tuned model for every use case.

**Mini reproduction:** Freeze a small pretrained language model and train layer-wise continuous prefixes for one bounded generation task using an existing implementation.

**Extension / tweak:** Compare a shared prefix against task-conditioned prefixes while documenting any extra task information.

**Research question:** When is a small trainable interface enough to change generation behavior?

**What you learn:** Conditioning, key/value prefixes, frozen-model gradient flow, and the distinction between prefix tuning and input-only soft prompts.

**Evaluation / deliverable:** Held-out task quality, trainable parameters, and failures on unfamiliar topics.

**Scope / validity note:** This is a mechanism reproduction. Keep data and generation settings fixed; conditional prefixes are our proposed extension.

## 02. LoRA: change where adaptation capacity is placed

**Paper / reference:** [LoRA: Low-Rank Adaptation of Large Language Models](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/).

**Publication / evidence:** ICLR 2022.

**Business connection:** Specializing a shared base model for different domains.

**Mini reproduction:** Adapt a small pretrained language model using existing LoRA modules on one text task.

**Extension / tweak:** Compare attention-only adapters against attention-plus-MLP adapters, including a matched-trainable-parameter comparison where feasible.

**Research question:** Does adapter placement matter beyond the number of trainable parameters?

**What you learn:** Low-rank updates, transformer submodules, capacity allocation, and selective adaptation.

**Evaluation / deliverable:** Task quality, trainable parameters, peak memory, and regression checks.

**Scope / validity note:** Changing target modules usually changes capacity. Separate placement from rank/parameter-count effects; do not add quantization simultaneously.

## 03. QLoRA: retain adaptation quality with a quantized backbone

**Paper / reference:** [QLoRA: Efficient Finetuning of Quantized LLMs](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract.html).

**Publication / evidence:** NeurIPS 2023.

**Business connection:** Fine-tuning under constrained GPU memory.

**Mini reproduction:** Use a supported small language model and established trainer to adapt a four-bit backbone with LoRA.

**Extension / tweak:** Compare with higher-precision LoRA under the same adapter configuration and task data.

**Research question:** How much memory is saved, and where does quantization affect adaptation quality?

**What you learn:** Quantized frozen weights, trainable adapters, numerical precision, and memory measurement.

**Evaluation / deliverable:** Held-out quality, peak training memory, numerical failures, and runtime.

**Scope / validity note:** A small comparison does not reproduce the paper's large-model results. Match model, data order, optimizer, and evaluation; verify current hardware/library support first.

## 04. DPO: learn from preferred and rejected responses

**Paper / reference:** [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html).

**Publication / evidence:** NeurIPS 2023.

**Business connection:** Adapting style, helpfulness, or domain-specific response preferences.

**Mini reproduction:** Apply DPO to a small instruction model using a modest paired-preference dataset and an existing trainer.

**Extension / tweak:** Compare against supervised training on chosen responses alone.

**Research question:** What does the preference objective contribute beyond showing desirable answers?

**What you learn:** Reference policies, sequence likelihood ratios, behavioral objectives, and preference evaluation.

**Evaluation / deliverable:** Held-out preference judgments, task correctness, response length, and capability regressions.

**Scope / validity note:** Preference wins do not prove factuality. Start from the same checkpoint, record training budgets, and document judge biases.

## 05. MiniLLM: investigate a distillation objective

**Paper / reference:** [MiniLLM: Knowledge Distillation of Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8ac015d409635f196f9e3e9dcfb9a94e-Abstract-Conference.html).

**Publication / evidence:** ICLR 2024.

**Business connection:** Reducing model size for a specific workload.

**Mini reproduction:** Use compatible small teacher/student language models and the authors' implementation to reproduce a bounded reverse-KL distillation experiment.

**Extension / tweak:** Compare against forward-KL distillation with a documented sampling/training protocol.

**Research question:** How does divergence direction change which parts of the teacher distribution the student learns?

**What you learn:** Teacher/student distributions, on-policy sampling, objective design, and generative distillation.

**Evaluation / deliverable:** Held-out response quality, likelihood statistics, response diversity, and student serving cost.

**Scope / validity note:** MiniLLM includes more than swapping a loss label. Follow its optimization method or clearly label the experiment as simplified; access to teacher logits is required.

## 06. RAG: model uncertainty over supporting documents

**Paper / reference:** [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.neurips.cc/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf).

**Publication / evidence:** NeurIPS 2020.

**Business connection:** Knowledge-grounded question answering over changing corpora.

**Mini reproduction:** Use a small encoder-decoder and fixed retriever to implement a RAG-Sequence-style document-mixture objective on a QA subset.

**Extension / tweak:** Compare uniform versus retriever-derived document weights while holding retrieved passages fixed.

**Research question:** Does evidence weighting improve answering when retrieved documents have different relevance?

**What you learn:** Latent-document marginalization, retrieval scores, and conditional generation.

**Evaluation / deliverable:** Answer EM/F1, retrieval recall, distractor sensitivity, and runtime.

**Scope / validity note:** A retrieve-and-concatenate application is not the original RAG objective. A frozen retriever is a documented simplification.

## 07. Fusion-in-Decoder: combine multiple passages

**Paper / reference:** [Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering](https://aclanthology.org/2021.eacl-main.74/).

**Publication / evidence:** EACL 2021.

**Business connection:** Multi-document answering and support knowledge synthesis.

**Mini reproduction:** Adapt a small T5-style model to encode question-passage pairs independently and fuse their representations through decoder cross-attention.

**Extension / tweak:** Vary passage count with controlled distractors and a declared per-passage token policy.

**Research question:** When does additional evidence help, and when does irrelevant context harm generation?

**What you learn:** Encoder/decoder fusion, cross-attention, and evidence aggregation.

**Evaluation / deliverable:** Answer quality versus evidence count, memory, and latency.

**Scope / validity note:** More passages normally mean more tokens/compute. Report this tradeoff rather than attributing all effects to fusion quality.

## 08. Self-RAG: teach retrieval and critique decisions

**Paper / reference:** [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html).

**Publication / evidence:** ICLR 2024.

**Business connection:** Grounded answers with selective retrieval.

**Mini reproduction:** Use a released implementation/checkpoint to reproduce a small evaluation of retrieval and reflection-token behavior. A later training version can use a small annotated subset.

**Extension / tweak:** Compare adaptive retrieval against always-retrieve behavior using the same base checkpoint and evidence source.

**Research question:** Can learned retrieval/critique signals reduce unnecessary retrieval without worsening unsupported answers?

**What you learn:** Reflection tokens, conditional computation, supervision design, and support evaluation.

**Evaluation / deliverable:** Answer support, correctness, retrieval-call count, and failure examples.

**Scope / validity note:** Prompting an arbitrary model to critique is not a reproduction of Self-RAG training. Generated self-confidence is not verified support; inspect evidence.

## 09. Mini-LLaVA: connect vision to a language model

**Paper / reference:** [Visual Instruction Tuning](https://proceedings.neurips.cc/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html).

**Publication / evidence:** NeurIPS 2023.

**Business connection:** Visual assistants and image-grounded descriptions.

**Mini reproduction:** Connect a pretrained image encoder to a small language model with a trainable projector for captioning or narrow visual QA.

**Extension / tweak:** Compare a linear projector with a small MLP while keeping the backbones and training data fixed.

**Research question:** Is connector expressiveness a bottleneck for usable visual information?

**What you learn:** Modality alignment, visual token insertion, supervision, and staged adaptation.

**Evaluation / deliverable:** Task quality, correct/shuffled-image controls, and visual error cases.

**Scope / validity note:** Projector-only training reproduces part of the architecture, not full LLaVA instruction tuning. Suitable image-text supervision is required.

## 10. BLIP-2: learn a compact visual query interface

**Paper / reference:** [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://proceedings.mlr.press/v202/li23q.html).

**Publication / evidence:** ICML 2023.

**Business connection:** Image captioning and visual QA with reused backbones.

**Mini reproduction:** Use frozen pretrained vision/language backbones and existing cross-attention blocks to train a small learned-query connector.

**Extension / tweak:** Compare learned queries with pooled/projected image features at a matched output-token budget.

**Research question:** Does a learned visual bottleneck preserve more task-relevant information than simple pooling?

**What you learn:** Query tokens, cross-attention, connector capacity, and multimodal training.

**Evaluation / deliverable:** Task quality, image-dependence checks, token budget, and memory/runtime.

**Scope / validity note:** BLIP-2 has staged objectives; a miniature connector is a selected-mechanism reproduction. Keep the frozen language model in the connector's gradient path.

## 11. Flamingo: add visual cross-attention inside a language model

**Paper / reference:** [Flamingo: a Visual Language Model for Few-Shot Learning](https://papers.neurips.cc/paper_files/paper/2022/hash/960a172bc7fbf0177ccccbb411a7d800-Abstract-Conference.html).

**Publication / evidence:** NeurIPS 2022.

**Business connection:** Answering over sequences containing images and text.

**Mini reproduction:** Using an available open implementation and small compatible backbones, add resampled visual features and gated cross-attention modules to a language model.

**Extension / tweak:** Compare visual conditioning at fewer versus more language-model layers.

**Research question:** Where should visual information enter the language model to balance capability and cost?

**What you learn:** Gated fusion, visual resampling, interleaved inputs, and cross-attention placement.

**Evaluation / deliverable:** Visual QA/captioning quality, parameter counts, and sensitivity to image order.

**Scope / validity note:** Do not assume original Flamingo weights or training data are available. Name the open implementation; miniature adaptation cannot establish the original few-shot capability.

## 12. Donut: generate structured fields directly from a document image

**Paper / reference:** [OCR-free Document Understanding Transformer](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/8042_ECCV_2022_paper.php).

**Publication / evidence:** ECCV 2022.

**Business connection:** Receipt, form, or invoice field extraction.

**Mini reproduction:** Adapt an existing Donut checkpoint to generate a small structured output schema from public document images.

**Extension / tweak:** Compare full-image encoding with a predefined crop/tiling interface or a smaller output schema; choose one change first.

**Research question:** Which visual or output bottleneck limits reliable structured extraction?

**What you learn:** Vision encoder-decoder models, output serialization, and autoregressive structured prediction.

**Evaluation / deliverable:** Field-level exact match/F1, valid-output rate, and performance by text size/layout.

**Scope / validity note:** Schema-constrained formatting does not establish correct extraction. Preserve document-level splits and avoid template leakage.

## 13. Whisper: adapt a speech-to-text encoder-decoder

**Paper / reference:** [Robust Speech Recognition via Large-Scale Weak Supervision](https://proceedings.mlr.press/v202/radford23a.html).

**Publication / evidence:** ICML 2023.

**Business connection:** Transcribing specialized terminology or accented speech.

**Mini reproduction:** Evaluate and adapt a small pretrained Whisper model on a bounded public accent/domain dataset with existing audio preprocessing.

**Extension / tweak:** Compare decoder-only adaptation with limited encoder-plus-decoder adaptation.

**Research question:** Does domain mismatch primarily require acoustic adaptation or language-side adaptation?

**What you learn:** Audio representations, cross-attention, sequence loss, and selective fine-tuning.

**Evaluation / deliverable:** Word/character error rate, domain-term recall, speaker-disjoint results, and noise robustness.

**Scope / validity note:** This is downstream adaptation, not reproduction of large-scale weakly supervised pretraining. Keep evaluation speakers separate and track hallucinated speech on silence.

## 14. DDPM: add conditioning to an existing denoising model

**Paper / reference:** [Denoising Diffusion Probabilistic Models](https://proceedings.neurips.cc/paper_files/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html).

**Publication / evidence:** NeurIPS 2020.

**Business connection:** Understanding synthetic-image generation before evaluating augmentation value.

**Mini reproduction:** Use an existing small U-Net and scheduler to reproduce low-resolution noise-prediction training and reverse sampling.

**Extension / tweak:** Add class conditioning and compare against the unconditional model under matched settings.

**Research question:** Can the model follow conditioning while retaining diversity?

**What you learn:** Noise schedules, timestep embeddings, denoising objectives, and conditioning interfaces.

**Evaluation / deliverable:** Condition consistency, sample diversity, nearest-neighbor/memorization checks, and suitable quality measures.

**Scope / validity note:** No from-scratch U-Net is required. Attractive samples do not establish useful downstream synthetic data; that needs a separate held-out study.

## 15. ControlNet: extend a generator with spatial conditioning

**Paper / reference:** [Adding Conditional Control to Text-to-Image Diffusion Models](https://openaccess.thecvf.com/content/ICCV2023/html/Zhang_Adding_Conditional_Control_to_Text-to-Image_Diffusion_Models_ICCV_2023_paper.html).

**Publication / evidence:** ICCV 2023.

**Business connection:** Layout-, edge-, or structure-constrained visual generation.

**Mini reproduction:** Use a released diffusion model and control branch to reproduce one conditioning path and inspect zero-initialized residual connections.

**Extension / tweak:** Adapt a bounded control branch for a new spatial condition, or test robustness to noisy conditions.

**Research question:** How effectively can added control modules steer a generator without degrading its useful priors?

**What you learn:** Frozen-backbone extension, residual conditioning, zero initialization, and control strength.

**Evaluation / deliverable:** Condition adherence, image quality/diversity, and prompt sensitivity.

**Scope / validity note:** A new control type requires paired supervision. Choose one extension; full branch training can remain expensive despite freezing the base model.

## 16. Medusa: add multiple future-token prediction heads

**Paper / reference:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://proceedings.mlr.press/v235/cai24b.html).

**Publication / evidence:** ICML 2024.

**Business connection:** Potentially reducing sequential generation overhead.

**Mini reproduction:** Train a few auxiliary heads on an existing small causal model to predict subsequent token positions.

**Extension / tweak:** Compare independent heads with heads sharing an intermediate projection.

**Research question:** What future-token information is available in the current hidden state, and how does sharing affect it?

**What you learn:** Auxiliary heads, multi-offset losses, and decoding interfaces.

**Evaluation / deliverable:** Per-offset loss/top-k accuracy and parameter counts; accepted tokens and latency only if verification is implemented.

**Scope / validity note:** Head accuracy alone is not a demonstrated speedup. Candidate construction and verification are separate essential components of Medusa decoding.

## 17. Speculative decoding: combine a draft and target language model

**Paper / reference:** [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html).

**Publication / evidence:** ICML 2023.

**Business connection:** Reducing response latency without retraining the target model.

**Mini reproduction:** Use an existing draft-target implementation with compatible models to reproduce verified speculative generation.

**Extension / tweak:** Vary draft length while holding target, prompts, output budget, and decoding policy fixed.

**Research question:** When does draft verification save more work than drafting costs?

**What you learn:** Autoregressive bottlenecks, acceptance/rejection, and exact target-distribution preservation.

**Evaluation / deliverable:** Acceptance rate, latency, throughput, and correctness/distribution checks.

**Scope / validity note:** Use the actual correction algorithm. Exact distribution preservation does not mean sampled strings must match seed-for-seed; greedy equivalence is a different check.

## 18. vLLM/PagedAttention: investigate serving a generative model

**Paper / reference:** [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165).

**Publication / evidence:** SOSP 2023.

**Business connection:** Serving concurrent generative requests efficiently.

**Mini reproduction:** Use an existing serving engine to reproduce a bounded experiment with variable-length generation requests; study paged KV-cache allocation conceptually.

**Extension / tweak:** Change request-length mix or concurrency under a fixed model and hardware budget.

**Research question:** How do workload shape and memory management affect throughput at an acceptable tail latency?

**What you learn:** KV caches, batching, memory fragmentation, and serving-versus-model tradeoffs.

**Evaluation / deliverable:** Time to first token, inter-token latency, p95 latency, completed-request throughput, and memory.

**Scope / validity note:** This is an explicitly optional systems exercise. Running modern vLLM does not isolate the original PagedAttention contribution; engine comparisons bundle many optimizations.

# B. Adjacent Architecture and Representation Exercises

These entries are included because the user explicitly broadened the scope beyond strict generative AI. Their value is in model mechanisms and useful supporting capabilities.

## 19. CLM/Laya-inspired decision architectures

**Paper / reference:** [CLM repository and Laya model card](https://github.com/Contrastive-LM/CLM).

**Publication / evidence:** User-retained exploratory references; no peer-reviewed venue asserted here.

**Business connection:** Routing, typed decisions, and candidate selection.

**Mini reproduction:** Use a small existing backbone to score state/candidate compatibility, inspired by CLM. Study Laya's joint option-scoring alternative.

**Extension / tweak:** Compare separately encoded candidates with joint state-candidate encoding, or add image features later; choose one change first.

**Research question:** Does explicit candidate interaction improve decisions enough to justify additional compute?

**What you learn:** Bi-encoders, joint encoders, projection heads, and decision interfaces.

**Evaluation / deliverable:** Held-out selection accuracy, schema/candidate robustness, and latency.

**Scope / validity note:** CLM and Laya are not the same architecture. Laya: https://huggingface.co/convaiinnovations/laya . Keep this as an explicit user-requested exception, not an unverified claim of major-conference publication or broad commercial adoption.

## 20. SimCSE: learn useful embeddings from unlabeled text

**Paper / reference:** [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://aclanthology.org/2021.emnlp-main.552/).

**Publication / evidence:** EMNLP 2021.

**Business connection:** Domain search, similarity, and candidate representations supporting larger systems.

**Mini reproduction:** Train dropout-based contrastive views with an existing encoder and a bounded unlabeled corpus.

**Extension / tweak:** Compare pooled readouts or dropout strengths while fixing batch size and training data.

**Research question:** Which view/readout choices improve semantic representations without collapse?

**What you learn:** Contrastive objectives, stochastic views, negatives, and representation geometry.

**Evaluation / deliverable:** Similarity correlation or Recall@k, embedding variance, and failures.

**Scope / validity note:** This is a non-generative embedding exercise retained from the earlier collection. Labels used for hard negatives change the supervision setting.

## 21. I-JEPA: predict latent image representations

**Paper / reference:** [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html).

**Publication / evidence:** CVPR 2023.

**Business connection:** Learning visual representations without reconstructing every pixel.

**Mini reproduction:** Use existing transformer blocks and authors' training patterns for a small context-encoder/predictor/target-encoder experiment.

**Extension / tweak:** Compare structured target blocks with a different controlled masking strategy.

**Research question:** How does the prediction task affect useful visual semantics?

**What you learn:** Latent prediction, target updates, stop-gradient, and masking.

**Evaluation / deliverable:** Frozen-feature probe/retrieval results, variance diagnostics, and prediction loss.

**Scope / validity note:** I-JEPA is non-generative. A fixed pretrained target is a simplification, not equivalent to the original training procedure. Small-data training may not recover published representation quality.

## 22. BERT + Deep SVDD: adapt representations for one accepted class

**Paper / reference:** [BERT and Deep One-Class Classification](https://proceedings.mlr.press/v80/ruff18a.html).

**Publication / evidence:** BERT: NAACL 2019; Deep SVDD: ICML 2018.

**Business connection:** Out-of-scope intent/document detection.

**Mini reproduction:** Establish frozen BERT center-distance/One-Class SVM baselines, then test a carefully specified compactness-based projection or limited encoder adaptation.

**Extension / tweak:** Compare one versus multiple accepted-class prototypes, initially on frozen features.

**Research question:** Can the model reject out-of-class text without rejecting valid but unusual examples?

**What you learn:** One-class objectives, pooling, feature geometry, and collapse prevention.

**Evaluation / deliverable:** AUROC/PR metrics, accepted-class rejection, calibrated thresholds, and embedding-variance diagnostics.

**Scope / validity note:** This is your retained cross-paper idea, not a published exact BERT-SVDD reproduction. BERT: https://aclanthology.org/N19-1423/ . Original SVDD assumptions do not automatically transfer to biased/normalized pretrained modules; naive compactness and trainable heads can collapse.

## 23. CLIP: align visual and textual representations

**Paper / reference:** [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html).

**Publication / evidence:** ICML 2021.

**Business connection:** Image-text search and open-vocabulary recognition.

**Mini reproduction:** Use released image/text encoders to reproduce a small image-text retrieval or zero-shot evaluation.

**Extension / tweak:** Train small projection adapters on paired domain data; compare shared-space quality before and after adaptation.

**Research question:** Can domain alignment improve retrieval without degrading unrelated visual-language distinctions?

**What you learn:** Cross-modal contrastive learning, temperature, normalization, and two-tower architectures.

**Evaluation / deliverable:** Bidirectional Recall@k, held-out category tests, and negative-pair analysis.

**Scope / validity note:** CLIP is not a generative language model. Check prompt/class vocabulary effects and distinguish evaluating released weights from reproducing pretraining.

## 24. ColBERT: retain token-level information for retrieval

**Paper / reference:** [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832).

**Publication / evidence:** SIGIR 2020.

**Business connection:** Document search supporting grounded generation.

**Mini reproduction:** Use a pretrained checkpoint or small adaptation to reproduce token embeddings and MaxSim late-interaction ranking.

**Extension / tweak:** Prune document tokens using a predefined strategy and compare with random pruning at matched storage.

**Research question:** How much fine-grained matching information is needed for accurate retrieval?

**What you learn:** Multi-vector representations, late interaction, compression, and retrieval quality.

**Evaluation / deliverable:** MRR/nDCG, Recall@k, storage, and query latency.

**Scope / validity note:** This is an adjacent retrieval model, not a generator. Hold corpus, relevance labels, and candidate pool fixed.

## My Unbiased Assessment — Without Prioritizing

This collection contains different kinds of investigation. They should not be compared only by paper popularity.

| Type of work | What makes it bounded | Main hidden difficulty |
| --- | --- | --- |
| Frozen-backbone interfaces and heads | Smaller trainable components | Training data, gradient flow, and misleading shortcut solutions |
| Embedding and contrastive objectives | Clear representation-level comparisons | False negatives, collapse, and choosing a meaningful downstream task |
| Language-model adaptation | Reusable trainer and modest task | Data quality, evaluation bias, memory, and capability regressions |
| Multimodal connectors | Reuse vision and language backbones | Alignment data and proving the model uses the new modality |
| Predictive representation training | Well-defined mechanism | Target dynamics, non-collapse, and scale sensitivity |
| Inference/serving | Existing engines and models | Workload dependence and distinguishing algorithm gains from implementation gains |

A connector with few trainable parameters can still require substantial data and activation memory. A model that follows output formatting may still be wrong. Better training loss may not mean better representations. A speedup on one request-length distribution may not survive another workload.

No shortlist is selected here. Later prioritization can compare personal interest, business relevance, data availability, prerequisite gaps, compute budget, and the amount of credible learning evidence achievable in a bounded cycle.

## Format for Expanding a Selected Exercise

1. **What we will learn:** Explain the mechanism and why it exists.
2. **Reference materials:** Assign specific sections of one main paper and relevant implementation documentation.
3. **Questions:** Test architecture, objective, assumptions, and expected failures.
4. **Mini reproduction:** Define the smallest meaningful working version.
5. **Extension:** Change one meaningful factor after the baseline is trustworthy.
6. **Evaluation:** Select metrics, controls, data partitions, and failure checks.
7. **Stopping criterion:** Define when the exercise is complete, including a valid null/negative result.

## Common Experimental Rules

- Record what is pretrained, frozen, trained, replaced, or simplified.
- Include the simplest credible baseline and isolate the intervention.
- Preserve relevant model/data/training budgets; report intentional capacity/compute differences.
- Separate training, development/calibration, and final evaluation; prevent duplicate leakage.
- Match tokenization and likelihood normalization when comparing token-level objectives.
- Use held-out task evidence, not generated examples alone.
- Test whether a multimodal model actually uses images/audio using mismatched or missing-input controls.
- Inspect collapse, memorization, output-length bias, and shortcut features where relevant.
- Repeat decisive comparisons across seeds where feasible; do not make strong claims from one run.
- A frozen model can still need gradients through its operations to train an upstream connector.
- Check model/data licenses, available checkpoints, and current API support when implementing a selected exercise. No specific cloud provider, GPU purchase, or software version is prescribed here.

## Suggested Deliverable per Exercise

- One architecture/mechanism diagram.
- Concise answers to the main conceptual questions.
- A working baseline and mini reproduction using existing components.
- One controlled extension and reproducible run configuration.
- A results table, relevant curves, and failure examples.
- A short report explaining observations, limitations, and one justified next question.

## Progress and Open Decisions

This is a planning catalogue. No new training, benchmark, or experiment results are claimed.

Open decisions include which exercise to select, dataset, backbone/checkpoint, trainable modules, precise objective, calibration/evaluation protocol, cloud budget, and run budget. Resolve them for one selected exercise, not all 24 in advance.

## Continuation Prompt

> Use this catalogue as an unranked candidate pool. I want architecture-level experiments using existing models and modules, not compulsory low-level reimplementation. Preserve continuity with the earlier exercises, including CLM/Laya, SimCSE, prefix tuning, LLaVA, BLIP-2, I-JEPA, DPO, Medusa, and BERT + Deep SVDD. First help me choose based on interest, data, compute, and available time. Then expand only the selected exercise into targeted readings, conceptual questions, coding tasks, one extension, and completion criteria. Do not fix my entire research direction around a single example.

## Offline Use

This Markdown file contains the full exercise descriptions and references. External papers, code, model weights, and datasets are not embedded. Download selected materials before offline study; cloud training/serving needs connectivity.

