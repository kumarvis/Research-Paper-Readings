# Model Adaptation and Research: Nine Exercises

**For:** Kumar Vishal  
**Date:** 10 November 2026  
**Working budget:** Approximately six focused hours per week  
**Approach:** Understand a published mechanism → reproduce a manageable version using existing components → modify one meaningful element → investigate what changes.

## How to Use This Collection

These are independent exercise candidates, not nine simultaneous projects or a fixed compulsory sequence. Choose one bounded investigation, complete a baseline and one comparison, then use the experience to choose the next.

Your learning preference is to understand the full architecture through reading or video before implementing. Reuse pretrained models, PyTorch modules, and established training libraries. Implement the part you are investigating; there is no requirement to rebuild attention or a training framework from scratch.

“Mini reproduction” means reproducing a selected mechanism on a smaller model/task. It does not promise the original paper's benchmark numbers. Extensions and research questions below are proposed experiments, not claims from the papers. No exercise has been reported completed.

Exercises 1–8 preserve the previously proposed collection. Exercise 9 adds your recommendation: extending BERT for one-class learning with a Deep SVDD-inspired objective.

## 1. Convert a Language Model into a Candidate-Selection Model

**References:** [CLM](https://github.com/Contrastive-LM/CLM) and [Laya](https://huggingface.co/convaiinnovations/laya).

**Mini reproduction:** Use a small pretrained backbone to encode a question/state and candidate answers. Train projection heads that score compatibility.

**Extension:** Compare two designs:

- Encode state and candidates separately, then score their embeddings.
- Encode them jointly, then score each candidate.

**Research question:** Does allowing direct interaction between state and candidate improve decisions enough to justify the additional computation?

**What you learn:** Bi-encoders versus joint encoding, pooling, projection heads, candidate-ranking losses, and variable answer spaces. The source projects provide concrete examples of distinct decision architectures.

**Evaluation / deliverable:** Held-out candidate-selection accuracy, latency under the same measurement conditions, and error examples. Include unseen candidate wording or schemas where feasible; do not assume that an open answer interface guarantees generalization.

**Scope note:** CLM uses separate state/candidate representations; Laya's model card describes a bidirectional backbone and option-marker decision scoring. A small comparison inspired by these designs is not a faithful reproduction of every training component in either project. Backbone choice, including a smaller Qwen-family model, is a later implementation decision after checking memory and feature-extraction support.

## 2. Turn a Pretrained Encoder into a Better Embedding Model

**Reference:** [SimCSE: Simple Contrastive Learning of Sentence Embeddings](https://aclanthology.org/2021.emnlp-main.552/).

**Mini reproduction:** Start with a pretrained text encoder. Train with two dropout-generated views of the same sentence and a contrastive objective—the central unsupervised SimCSE mechanism.

**Extension:** Compare pooled representations or introduce carefully selected hard negatives.

**Research question:** Which change improves semantic similarity or retrieval without collapsing the embedding space?

**What you learn:** How an existing architecture acquires a new capability through its objective. This directly addresses your interest in learning powerful embeddings.

**Evaluation / deliverable:** Compare the original encoder and adapted encoder on a fixed held-out semantic similarity or retrieval task. Report Spearman correlation or Recall@k as appropriate, plus embedding variance and failure examples.

**Scope note:** Select one extension at a time. Preserve a genuinely unsupervised variant if claiming to reproduce unsupervised SimCSE; using labeled negatives changes the supervision setting.

## 3. Teach a Frozen Language Model through Trainable Prefixes

**Reference:** [Prefix-Tuning: Optimizing Continuous Prompts for Generation](https://aclanthology.org/2021.acl-long.353/).

**Mini reproduction:** Freeze a small language model and train continuous prefixes for one bounded generation task, using an existing implementation.

**Extension:** Compare a shared prefix with prefixes conditioned on task or input category.

**Research question:** When does a small trainable interface provide sufficient adaptation, and when does it become a bottleneck?

**What you learn:** Conditioning, trainable parameter placement, gradient flow through frozen models, and the distinction between input-only soft prompts and layer-wise prefixes.

**Evaluation / deliverable:** A baseline/adapted comparison on held-out examples, trainable parameter counts, and representative success/failure cases. Use task-appropriate metrics rather than training loss alone.

**Scope note:** Conditioning prefixes on task/category is our proposed extension. Keep data and evaluation comparable, and document any extra task/category information provided to the conditional model.

## 4. Give a Small Language Model Visual Inputs

**Reference:** [Visual Instruction Tuning — LLaVA](https://arxiv.org/abs/2304.08485).

**Mini reproduction:** Connect an existing vision encoder to a small language model through a trainable projector. Begin with image captioning or a narrowly defined visual question-answering task.

**Extension:** Compare a linear projector with a small MLP while keeping visual features, training data, and language model fixed.

**Research question:** Is the connector sufficiently expressive to make visual information usable by the language model?

**What you learn:** Modality alignment, visual-token insertion, supervision, and frozen versus trainable components. LLaVA provides the reference pattern of connecting a vision encoder and language model.

**Evaluation / deliverable:** Task results for the two connectors, qualitative failure analysis, and image-dependence checks using correct, shuffled, or missing images.

**Scope note:** A small projector-only experiment reproduces part of the mechanism, not the entire original instruction-tuning pipeline. Adding a vision encoder does not by itself establish image understanding; suitable paired supervision and evaluation are required. Keep the frozen language model in the gradient path while training its input connector.

## 5. Replace Many Image Tokens with Learned Query Tokens

**Reference:** [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](https://proceedings.mlr.press/v202/li23q).

**Mini reproduction:** Build a small query-based connector between frozen image features and a frozen language model. Use existing cross-attention modules.

**Extension:** Compare a fixed number of learned queries against simple pooled or projected image tokens.

**Research question:** How much visual information can a compact learned interface preserve?

**What you learn:** Cross-attention, information bottlenecks, query tokens, and multimodal training. BLIP-2 uses a Querying Transformer and staged training; our reduced connector experiment would reproduce selected mechanisms, not the full system.

**Evaluation / deliverable:** Task accuracy or captioning evaluation, connector parameter count, visual-token budget, and runtime/memory measurements where practical.

**Scope note:** Match output-token budgets when isolating connector architecture. A separate query-count sweep investigates compression and should be labeled separately. Begin with a narrow task; full BLIP-2 pretraining is beyond the intended initial scope.

## 6. Predict Hidden Representations Instead of Reconstructing Pixels

**Reference:** [I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html).

**Mini reproduction:** Use existing transformer blocks to build a small context encoder, predictor, and target encoder. Predict representations of masked image regions.

**Extension:** Change the masking strategy while holding the remaining setup fixed.

**Research question:** Does predicting larger, spatially structured regions produce different representations from predicting scattered small regions?

**What you learn:** Predictive representation learning, target networks, masking, and downstream evaluation. Predicting target-block representations from context is central to I-JEPA.

**Evaluation / deliverable:** Compare representations using a fixed downstream probe or retrieval evaluation, alongside prediction loss and representation-variance diagnostics.

**Scope note:** This is a more demanding training investigation. A frozen-target simplification should be labeled as such because it changes the original learning setup. A low prediction loss alone does not demonstrate useful representations. Document the target update and stop-gradient behavior.

## 7. Change a Language Model's Behavior through Preferences

**Reference:** [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).

**Mini reproduction:** Take a small instruction model and a modest dataset of preferred/rejected responses. Apply DPO using an existing training library.

**Extension:** Compare preference training with supervised training on preferred responses alone.

**Research question:** What does the preference objective contribute beyond simply showing the model desirable answers?

**What you learn:** Objective design, reference policies, sequence likelihoods, and behavioral evaluation. DPO provides a preference-training approach without requiring a separately fitted reward model.

**Evaluation / deliverable:** Held-out preference comparisons, task success, response-length statistics, and a small set of capability/regression checks. Document whether evaluation uses human judgments, an automated judge, or a task-specific rule.

**Scope note:** Start both conditions from the same checkpoint and record training budgets. Do not infer better factuality or reasoning merely from preference win rate. Any automatic judge needs a documented protocol and bias checks.

## 8. Add Heads That Predict Further into the Future

**Reference:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://proceedings.mlr.press/v235/cai24b.html).

**Mini reproduction:** Add small heads to a pretrained causal language model to predict several future token positions.

**Extension:** Compare independent heads with heads that share intermediate parameters.

**Research question:** How predictable are later tokens from the current representation, and how does head design affect that predictability?

**What you learn:** Auxiliary prediction heads, multi-step objectives, and architectural extensions.

**Evaluation / deliverable:** Per-offset prediction loss/top-k accuracy, trainable parameter counts, and error patterns. If implementing decoding, measure accepted tokens per verification and end-to-end latency against the same baseline.

**Scope note:** Future-token accuracy alone does not demonstrate inference acceleration. Medusa also uses candidate construction and verification; claiming speedup requires implementing and measuring that path. Training the heads is the initial exercise; optimized decoding is a separate extension.

## 9. Extend BERT for One-Class Learning with Deep SVDD

**Origin:** Kumar's recommended addition.

**References:**

- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/).
- [Deep One-Class Classification — Ruff et al., 2018](https://proceedings.mlr.press/v80/ruff18a.html).
- [Deep SVDD authors' PyTorch implementation](https://github.com/lukasruff/Deep-SVDD-PyTorch).

**Mini reproduction:** Use a pretrained BERT encoder to represent text from one accepted class, such as one intent or document type. First establish frozen-embedding center-distance and One-Class SVM baselines. Then adapt a small projection and/or a limited part of BERT with a carefully specified Deep SVDD-inspired objective that encourages accepted examples to occupy a compact region around a fixed center.

**Extension:** Compare one center with several normal-class prototypes, or compare frozen BERT against limited encoder adaptation. Choose one extension first rather than changing both simultaneously.

**Research question:** Can one-class adaptation of BERT improve rejection of out-of-class text while preserving the diversity of valid examples, compared with using frozen embeddings and a classical one-class detector?

**What you learn:** Adapting a general pretrained language encoder to one-class objectives; pooling choices; representation geometry; center initialization; collapse risks; and the distinction between changing the decision boundary and changing the representation.

**Evaluation / deliverable:** Train the one-class model on accepted-class training examples. Evaluate on held-out accepted and out-of-class examples, reporting AUROC, a clearly labeled precision–recall metric, and out-of-class detection at a fixed accepted-class rejection rate. Include score distributions, accepted-class coverage, and embedding-variance diagnostics. Set any decision threshold on a separate calibration split, not the final test data.

**Scope note:** This is an adaptation of Deep SVDD to BERT, not an exact reproduction of the original paper's architectures. BERT contains biases, normalization, and residual paths, so the original method's architectural conditions cannot simply be assumed to hold. A naive compactness objective can collapse representations; a frozen backbone with a trainable head does not automatically prevent head collapse. Review the paper's constraints, retain a fixed nontrivial center where appropriate, and explicitly justify and monitor the adaptation strategy before interpreting results. If additional anti-collapse or representation-preservation losses are introduced, name them as modifications.

### Suggested bounded progression for Exercise 9

1. Choose one accepted class and define data partitions and error meanings.
2. Extract BERT embeddings using one documented pooling method.
3. Establish frozen-feature baselines with no encoder training.
4. Specify the adaptation objective, trainable modules, center initialization, and collapse diagnostics.
5. Train one compact adaptation and compare against the frozen baselines.
6. Select one extension only after the baseline comparison is trustworthy.

The accepted class need not be defect-free or semantically homogeneous. Explicitly define whether it represents normal inputs, nuisance examples, one business intent, or another distribution. If negative examples are used for training, record the changed supervision setting rather than calling it strictly one-class training.

## My Unbiased Assessment

For your current position, these candidates have different entry costs:

| Starting point | Assessment |
| --- | --- |
| **SimCSE** | Strong first investigation: clear mechanism, direct connection to embeddings, manageable modifications |
| **Small decision model inspired by CLM/Laya** | Strong architectural exercise with tangible outputs; candidate construction and evaluation need care |
| **Prefix tuning** | Good introduction to adapting frozen language models |
| **Mini-LLaVA** | Strong bridge from your CV background into language models; data and training setup require more effort |
| **BLIP-2-style connector, I-JEPA, Medusa** | Valuable deeper investigations after one smaller cycle |
| **DPO** | Good for learning-objective exploration, with less emphasis on changing architecture |
| **BERT + Deep SVDD** | Strong match for your one-class/representation-learning interest; start with frozen-feature baselines, then investigate carefully controlled adaptation and collapse risks |

**My first shortlist would be SimCSE, the decision-model comparison, and mini-LLaVA.** They represent three different directions: learning representations, designing decision architectures, and connecting modalities. **BERT + Deep SVDD is an additional strong starting candidate if the one-class question is what you most want to investigate now.** It is not automatically simpler than SimCSE: the frozen baselines are straightforward, while a sound trainable one-class objective requires more care.

We should select one bounded experiment, complete it, and use your experience to choose the next. Your six-hour budget makes that feedback more useful than committing now to another rigid twelve-week curriculum.

For every chosen exercise, prepare the same concrete package: architecture explanation, targeted reading, questions, reusable components, mini reproduction, one extension, evaluation, and a stopping criterion. Limit low-level implementation to the part being investigated.

### Detailed Scope Comparison

This is a judgment about initial scope, not a guarantee of runtime or cloud cost. Actual effort depends on the dataset, model, available compute, and implementation gaps.

| Exercise | Main interest | Initial scope assessment |
| --- | --- | --- |
| 1. Candidate-selection model | Decision architecture and interaction | Good architectural entry point; data/evaluation need care |
| 2. SimCSE | Embeddings and learning objectives | Strong compact first investigation |
| 3. Prefix tuning | Frozen-model adaptation | Bounded if using an established implementation |
| 4. Mini-LLaVA | Adding visual capability | Good CV-to-language bridge; greater training/setup effort |
| 5. BLIP-2-inspired connector | Cross-attention and token compression | Deeper multimodal investigation |
| 6. I-JEPA | Predictive representation learning | More demanding; requires careful training diagnostics |
| 7. DPO | Behavioral learning objectives | Accessible with an existing trainer; evaluation is central |
| 8. Medusa-inspired heads | Multi-token prediction | Head-training is bounded; verified decoding is a larger step |
| 9. BERT + Deep SVDD | One-class representation adaptation | Frozen baselines are bounded; non-collapse adaptation needs care |

## Common Working Format for Any Selected Exercise

1. **Understand:** Draw the architecture; explain the input, trainable components, loss, and output.
2. **Read selectively:** One main paper/model reference plus implementation documentation.
3. **Establish a baseline:** Run a simple valid alternative before the extension.
4. **Reproduce the mechanism:** Reuse existing models/modules; document simplifications.
5. **Change one thing:** Write a hypothesis and freeze the comparison protocol.
6. **Evaluate:** Hold data partitions and relevant budgets fixed; report failures as well as gains.
7. **Reflect:** Decide whether to extend the topic or try a different exercise.

### Standard completion checklist

- [ ] I can explain the mechanism and its assumptions.
- [ ] I have a working baseline and a documented mini reproduction.
- [ ] I changed one meaningful factor or clearly separated multiple comparisons.
- [ ] I used held-out evaluation and recorded configuration, seed, and training budget.
- [ ] I checked for task-specific shortcuts or collapse.
- [ ] I wrote a concise result, limitations, and one justified next step.

## Continuation Context

The former transformer-from-scratch and weight-tying plans are prior options, not mandatory prerequisites for this collection. Kumar found the low-level walkthrough useful for clarifying that he wants architecture-level experimentation with reusable components. Do not turn one example into a fixed specialization or prescribe all nine projects as a rigid schedule.

Start with one chosen exercise and expand only that exercise into objectives, targeted readings, conceptual questions, implementation tasks, one controlled comparison, and a stopping criterion. Preserve the six-hour weekly budget and concept-first learning style.

## Offline Use

This file contains all nine exercise descriptions and the working framework. Papers, code, model weights, and datasets are external links and are not embedded. Download the selected materials before working offline. Cloud training requires connectivity.
