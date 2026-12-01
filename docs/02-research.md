# 02 — Research on Existing Solutions

Five existing approaches, what each does well, and the gap this project targets.

## Summary

| # | Solution | Type | Strengths | Gaps |
|---|---|---|---|---|
| 1 | **CUAD** dataset + fine-tuned extractive QA models (Hendrycks et al., NeurIPS 2021 Datasets & Benchmarks) | Paper / benchmark | 510 contracts, 41 clause categories, 13k+ expert labels; open licence (CC BY 4.0); a standard way to evaluate | The reported transformer baselines (e.g. DeBERTa-xlarge, ~48% AUPR) need fine-tuning, struggle on rare categories, and return spans with no reasoning or cross-reference handling |
| 2 | **Commercial contract-AI platforms** (Kira/Litera, Luminance, Harvey) | Commercial tools | Production-grade, built-in clause libraries, workflow integration | Enterprise pricing and onboarding put them out of reach for small teams; closed models; accuracy claims can't be checked independently |
| 3 | **RAG frameworks** (LlamaIndex, LangChain) | Open-source frameworks | Fast to prototype: loaders, chunkers, vector stores, agent abstractions | Default "top-k chunks → answer" pipelines miss clauses split across sections or hidden behind defined terms; no built-in check that quotes are real; generic, with no domain evaluation |
| 4 | **Long-context single call** (the whole contract in a 1M-token context window, optionally with the Anthropic Citations API) | LLM technique | Very simple; sees the whole document; Citations returns character-level source spans | Cost and latency grow with document length *for every question*; recall drops for information in the middle of long inputs ("Lost in the Middle", Liu et al., TACL 2024); no structured self-check |
| 5 | **Evaluation and reflection research**: RAGAS (Es et al., 2023), LegalBench (Guha et al., 2023), Self-RAG (Asai et al., 2023), ContractNLI (Koreeda & Manning, 2021) | Papers / tools | Metrics for faithfulness and context relevance; legal reasoning benchmarks; the idea of a model critiquing its own retrieval and output | Building blocks and benchmarks, not working contract-review systems |

## Details

### 1. CUAD — Contract Understanding Atticus Dataset
- **What it is:** Commercial contracts from SEC EDGAR filings, labelled by law students and lawyers. Each label is a (category, text span) pair: for example, every sentence that is a "Change of Control" clause.
- **Why it matters here:** It gives **ground truth** for O1–O4. It is the test set for this project.
- **Gap:** The paper's models are extractive span predictors. They can't explain an answer, follow "see Section 12", or say "the cap exists but excludes IP indemnity".

### 2. Commercial platforms
- These show that the market need is real and that clause extraction is a valued workflow.
- **Gap:** Not accessible or transparent. This project's evaluation is fully reproducible on public data.

### 3. LlamaIndex / LangChain
- Strong general-purpose RAG and agent tooling.
- **Gap:** Naive fixed-size chunking cuts clauses in half. Top-k similarity retrieval returns *similar-sounding* boilerplate rather than the operative clause. Nothing checks that a cited quote exists in the source.
- **Decision:** Don't adopt a heavy framework. Write a thin, inspectable pipeline: section-aware chunking, hybrid retrieval, and a hand-written tool loop on the Anthropic SDK, so each stage can be measured separately.

### 4. Long-context single call
- With modern 1M-token context windows, "just paste the whole contract" is a **strong, honest baseline**, not a straw man.
- **Gap:** Every question pays for the whole document again. Prompt caching softens this, but the first question on each contract still pays in full. Answers aren't structurally verified.
- **Decision:** Use this as the **primary baseline** (B1).

### 5. Evaluation and reflection research
- From **RAGAS:** split quality into *faithfulness* (is the answer supported by the quote?) and *retrieval quality* (did we find the right passage?). These map to O3 and O2.
- From **Self-RAG and reflection work:** add an explicit verification step before an answer is accepted.
- From **LegalBench and ContractNLI:** treat "clause absent" as a first-class answer that must be measured (O4), not an afterthought.

## What the research leaves open

No accessible, open, *measured* tool combines:
1. agent-style multi-step search (cross-references and defined terms),
2. **verbatim, offset-checked evidence** for every claim,
3. an explicit verification step, and
4. a reproducible evaluation against expert labels and simpler baselines.

That combination is what this project builds.

## References

- Hendrycks, D., Burns, C., Chen, A., Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review.* NeurIPS Datasets & Benchmarks. https://www.atticusprojectai.org/cuad
- Liu, N. F. et al. (2024). *Lost in the Middle: How Language Models Use Long Contexts.* TACL.
- Es, S. et al. (2023). *RAGAS: Automated Evaluation of Retrieval Augmented Generation.* arXiv:2309.15217.
- Guha, N. et al. (2023). *LegalBench: A Collaboratively Built Benchmark for Measuring Legal Reasoning in LLMs.* NeurIPS Datasets & Benchmarks.
- Asai, A. et al. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* arXiv:2310.11511.
- Koreeda, Y., Manning, C. (2021). *ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts.* Findings of EMNLP.
- Anthropic. *Citations* and *Tool use* documentation. https://platform.claude.com/docs
