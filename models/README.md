# Learned PPDDL models

Each model is stored under its cross-validation fold. Every domain in this
directory contains the complete 26-action augmented schema set.

```text
models/
  nspin/
    domain_0.ppddl
    domain_1.ppddl
    ...
    domain_8.ppddl
```
-   Each `domain_<n>.ppddl` corresponds to fold `n`.
- `nspin`: Domains learned from the data-driven workflow with llm refinement of preconditions on llm imputed sequences. 
- `nspin_without_refinement_completed`: Domains learned from the data-driven workflow without llm refinement of preconditions on llm imputed sequences. 
- `nspin_without_refinement_cleaned_onlu`: Domains learned from the data-driven workflow without llm refinement of preconditions or imputation of sequences.
- `llm_only_ppddls`: Domains constructed by LLMs without any data
- `llm_with_example_imputed`: Domains consturcted by LLMs provided with an LLM Imputed predicate sequence


