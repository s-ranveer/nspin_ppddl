# Submission pipeline

This directory contains the code for NSPIN and the other baselines for creating PPDDL models from surgical notes. 
The submission does not contain surgical notes, grounded sequences, or example
data due to privacy concerns.

The main pipeline is:

```surgical notes
    -> ground predicates
    -> create sequences
    -> clean predicate sequences
    -> optional completion and alignment (merging) of sequences
    -> learn the data driven PPDDL model using the sequences
    -> refine the preconditions using data
    -> optional, use an LLM to learn a PPDDL directly
    -> Evaluate the learnt PPDDLs against data
    -> Sample sequences and generate notes from the data
```


## Installation

The project was tested on Linux with Python 3.10
```bash
conda create --name nspin python=3.10
conda activate nspin
python -m pip install pm4py anthropic edit-distance pandas tqdm clingo vllm
```


`pm4py` is used during PPDDL construction, `edit_distance` and `clingo` is used during sequence alignment and merging, `vllm` is needed for note grounding and predicate completion and `anthropic` is needed for PPDDL generation, PPDDL refinement, and note generation.

The scripts expect the current working directory to be the repository root,
or paths should be supplied explicitly. An Anthropic key may be supplied with
`--api-key-file api_key` or the `ANTHROPIC_API_KEY` environment variable.

## Note:
1. Unless stated otherwise, the default values were the final hyperparameters used for experimentation

2. The first argument of a grounded predicate is treated as the patient/case ID
and removed before PPDDL matching. The classification JSON must contain
`action` and `observation` lists. The grounding dictionary maps observation
names to their PPDDL feature argument names.

3. If multiple generations were done for a data point, the different seeds were always [0-4]

## Recommended execution order

### 1. Create predicate groundings from surgical notes. 

Use this only when starting from operation-note CSV files. It calls vLLM and
requires the medical language model, prompts, and note data.

```bash
python create_predicate_groundings.py \
  --predicate_templates predicate_templates/appendectomy/templates.txt \
  --operation_notes_dir path/to/processed_notes \
  --prompt_dir path/to/prompts \
  --surgeon surgeon_name \
  --procedure appendectomy \
  --output_dir outputs/groundings
```

Arguments:

- `--predicate_templates`: predicate-template text file. 
- `--operation_notes_dir`: directory containing `train.csv` and `test.csv`. 
- `--prompt_dir`: directory containing the system and user prompts for extraction.
- `--model_name`: vLLM model. Default: `google/medgemma-27b-text-it`.
- `--surgeon`: surgeon label used for output organization. Default: empty.
- `--procedure`: procedure label. Default: empty. Not useful for only one surgery (appendectomy)
- `--vllm_seed`: vLLM seed. Default: `0`. Would change over multiple runs [0-4]
- `--max_total_tokens`: maximum prompt plus output tokens. Default: `6144`.
- `--max_new_tokens`: maximum generated tokens. Default: `2048`.
- `--output_dir`: grounding output directory.
- `--debug`: process only a small debug subset. Default: `False`.
- `--tensor_parallel_size`: number of GPUs. Default: `4`. (Changes based on hardware)
- `--batch_size`: inference batch size. Default: `8`. (Changes based on hardware)

### 2. Clean grounding output into predicate sequences
This file would convert the output for the previous file into sequence of predicates.
Owing to LLM Hallucinations and errors, it also cleans the extracted sequences to try mitigate such issues.

```bash
python submission_code/create_sequences_from_groundings.py \
  --input_path outputs/groundings \
  --output_path outputs/cleaned_sequences \
  --input_mode groundings
```

Arguments:

- `--input_path`: input JSON/JSONL file or recursively searched directory. Default: empty.
- `--output_path`: output file or directory. Default: empty.
- `--max_consecutive_repeats`: allowed consecutive duplicate predicates (name and arguments match exactly). Default: `1`.
- `--max_pattern_repeats`: allowed repetitions of a short pattern. Default: `2`.
- `--pattern_length_range`: pattern lengths to inspect as `min,max`. Default: `2,5`.
- `--max_iterations`: maximum cleanup iterations. Default: `3`.
- `--remove-all-duplicates`: remove every repeated predicate, retaining the first. Default: disabled.
- `--input_mode`: `groundings` or `completed`. Default: `groundings`. (Not relevant)

### 3. Complete sequences
We compute the cleaned sequences using LLMs by providing them with only the predicate templates and cleaned_sequences

```bash
python complete_predicate_sequences.py \
  --input_folder outputs/cleaned_sequences \
  --output_folder outputs/completed_sequences \
  --predicate_templates predicate_templates/appendectomy/templates.txt \
  --prompt_dir path/to/prompts
```

Arguments:

- `--input_folder`: cleaned sequence directory. Default: empty.
- `--output_folder`: completed sequence directory. Default: empty.
- `--predicate_templates`: predicate-template file. Default: empty.
- `--prompt_dir`: completion-prompt directory. Default: empty.
- `--model_name`: vLLM model. Default: `google/medgemma-27b-text-it`.
- `--vllm_seed`: vLLM seed. Default: `0`. Differs across runs 
- `--max_total_tokens`: maximum prompt plus output tokens. Default: `6144`.
- `--max_new_tokens`: maximum generated tokens. Default: `1024`.
- `--tensor_parallel_size`: number of GPUs. Default: `4`. (Depends upon hardware)
- `--batch_size`: inference batch size. Default: `8`. (Depends upon hardware)
- `--resume`: skip existing output files. Default: disabled. 
- `--debug`: process one patient and print output. Default: disabled.
- `--debug_patient_id`: patient to debug. Default: empty.
- `--diff_suffix`: suffix for completion-diff files. Default: `.diff.json`.

### 4. Align repeated runs (optional)
Once multiple sequences are created for the same note, we align them using Kemeny Rank Aggreation. Uses ASP with a Clingo Solver to get the final sequence
```bash
python grounding_sequences_alignment.py \
  --data_path outputs/completed_sequences \
  --rules_file alignment_rules.lp \
  --output_file outputs/aligned_sequences.json
```

Arguments:

- `--data_path`: directory containing sequence JSONL files. Default: empty.
- `--rules_file`: Clingo alignment rules. Default: `alignment_rules.lp`.
- `--output_file`: aligned JSON output. Default: empty.
- `--workers`: parallel worker count. Default: `16`. (Depends upon hardware)
- `--asp_time_limit`: seconds per ASP solve; `0` means unlimited. Default: `0`. 

### 5. Learn data-driven PPDDL

This is the primary non-LLM PPDDL learner. It learns an action directly follows graph to get the action context, collects  observation effects, uses them to create preconditions and effects for the actions (action schemas) to generate the final PPDDL

```bash
python learn_data_driven_ppddl.py \
  --sequences outputs/aligned_sequences.json \
  --cv-json folds.json \
  --classification predicate_templates/appendectomy/template_classification.json \
  --templates predicate_templates/appendectomy/template_groundings_dict.json \
  --output-root outputs/data_driven_ppddl \
  --fold 0
```

Arguments:

- `--sequences`: The JSON for the sequences to learn from
- `--cv-json`: cross-validation fold JSON. Default: `folds.json`.
- `--output-root`: root directory for fold outputs. Default:
- `--classification`: action/observation classification JSON. Default: `predicate_templates/appendectomy/template_classification.json`.
- `--templates`: grounding dictionary JSON. Default: `predicate_templates/appendectomy/template_groundings_dict.json`.
- `--predicate-key`: sequence field to model. Default: `merged`.
- `--min-sequence-length`: minimum case length for sequences to be considered. Default: `5`.
- `--min-edge-count`: minimum DFG edge count. Default: `1`.
- `--min-edge-fraction`: minimum outgoing-edge fraction. Default: `0`.
- `--obs-window`: preceding action-observation window. Default: `3`.
- `--obs-coverage`: fraction of observations required for a clause. Default: `0.8`.
- `--obs-max-clauses`: maximum observation clauses per action. Default: unlimited (`None`).
- `--overwrite-predicates`: comma-separated predicates whose older values are replaced. Default: empty.
- `--alpha`: probability smoothing parameter. Default: `1.0`.
- `--min-prob`: minimum effect probability retained. Default: `0.01`.
- `--fold`: process one fold; omitted means all folds. Default: `None`.

### 6. Learn/evaluate the action predictor

`learn_action_predictor_generation.py` learns the next-action distributions. This is required for samping and evaluation for next action prediction

```bash
python submission_code/learn_action_predictor_generation.py \
  --train-sequences outputs/aligned_train.json \
  --test-sequences outputs/aligned_test.json \
  --classification predicate_templates/appendectomy/template_classification.json \
  --templates predicate_templates/appendectomy/template_groundings_dict.json \
  --model action_obs \
  --output-csv outputs/action_metrics.csv \
  --per-step-csv outputs/action_steps.csv
```

Arguments:

- `--train-sequences`, `--test-sequences`: required train/test JSON files.
- `--classification`: classification JSON. Default: `predicate_templates/appendectomy/template_classification.json`.
- `--templates`: grounding dictionary JSON. Default: `predicate_templates/appendectomy/template_groundings_dict.json`.
- `--predicate-key`: sequence field. Default: `merged`.
- `--model`: `dfg` or `action_obs`; required. (dfg ignores observation conext)
- `--alpha`: smoothing parameter. Default: `1.0`.
- `--epsilon`: probability floor. Default: `1e-9`.
- `--min-edge-fraction`: DFG edge pruning threshold. Default: `0.0`. (Not used)
- `--min-prob`: probability pruning threshold. Default: `0.01`. 
- `--allow-global-fallback`: permit global next-action fallback. Default: disabled.
- `--top-k`: comma-separated metrics, such as `1,3,5`. Default: `1,3`.
- `--obs-window`: observation history length. Default: `3`.
- `--overwrite-predicates`: comma-separated overwrite predicates. Default: empty.
- `--ppddl-domain`: optional PPDDL domain for filtering. Default: `None`.
- `--calibrated-inapplicable-prob`: probability floor for calibrated metrics. Default: `1e-9`.
- `--use-ppddl-filter`: enable PPDDL precondition filtering. Default: disabled.
- `--ppddl-filter-mode`: `hard` or `soft`. Default: `hard`. (`soft` is never considered)
- `--ppddl-soft-penalty`: multiplier for inapplicable actions in soft mode. Default: `0.2`.
- `--output-csv`: required aggregate metrics output.
- `--per-step-csv`: optional per-step metrics output. Default: `None`.

### 7. Sample sequences under TADR constraints

This is the main generation command. Candidate actions come from the learned
action model, while `ppddl_runtime.py` filters them using grounded PPDDL
preconditions. Completed actions and illegal grounded actions are excluded.

```bash
python sample_sequences.py \
  --domain path/to/learned/domain.ppddl \
  --train-sequences outputs/aligned_train.json \
  --classification predicate_templates/appendectomy/template_classification.json \
  --templates predicate_templates/appendectomy/template_groundings_dict.json \
  --model action_obs \
  --search-mode beam \
  --num-sequences 10 \
  --max-steps 30 \
  --output outputs/samples.json
```

Arguments:

- `--domain`: required learned PPDDL domain.
- `--train-sequences`: required sequences used to learn action probabilities.
- `--classification`: classification JSON. Default: `predicate_templates/appendectomy/template_classification.json`.
- `--templates`: grounding dictionary JSON. Default: `predicate_templates/appendectomy/template_groundings_dict.json`.
- `--predicate-key`: sequence field. Default: `merged`.
- `--model`: `dfg` or `action_obs`. Default: `action_obs`.
- `--search-mode`: `beam` or `sample`. Default: `beam`.
- `--num-sequences`: number of generated sequences. Default: `10`.
- `--max-steps`: maximum actions per sequence. Default: `30`.
- `--obs-window`: observation history length. Default: `3`.
- `--beam-width`: retained beam states. Default: `8`.
- `--candidate-width`: candidates expanded at each step. Default: `12`.
- `--beam-temperature`: final beam sampling temperature; `0` selects best. Default: `2.0`.
- `--repeat-penalty`: grounded-action repetition penalty. Default: `0.5`.
- `--predicate-repeat-penalty`: action-predicate repetition penalty. Default: `0.25`.
- `--observation-gain-bonus`: bonus for new observations. Default: `3.0`.
- `--overwrite-predicates`: comma-separated overwrite predicates. Default: empty.
- `--alpha`: action-model smoothing. Default: `1.0`.
- `--min-edge-fraction`: DFG pruning threshold. Default: `0.0`.
- `--min-probability`: probability pruning threshold. Default: `0.0`.
- `--allow-global-fallback`: allow global action fallback. Default: disabled.
- `--initial-state`: optional initial-state file. Default: `None`.
- `--max-sampling-attempts`: retry count in sampling mode. Default: `5`.
- `--max-identical-transition-repeats`: repeated-transition limit. Default: `2`.
- `--initial-state-mode`: `empirical` or `empty`. Default: `empirical`.
- `--seed`: random seed. Default: `0`.
- `--output`: required generated-sequence output JSON.

#### Note:
The beam search parameters are provided but it was not used in the experimenrs

### 8. Evaluate observations and TADR-conditioned next actions

```bash
python load_and_evaluate_ppddl_obs_actions.py \
  --train-sequences outputs/aligned_train.json \
  --test-sequences outputs/aligned_test.json \
  --ppddl-domain path/to/learned/domain.ppddl \
  --classification predicate_templates/appendectomy/template_classification.json \
  --templates predicate_templates/appendectomy/template_groundings_dict.json \
  --output-csv outputs/tadr_metrics.csv \
  --per-step-csv outputs/tadr_steps.csv
```

Arguments:

- `--train-sequences`, `--test-sequences`: required train/test JSON files.
- `--ppddl-domain`: required PPDDL domain.
- `--classification`: required classification JSON.
- `--templates`: required grounding dictionary JSON.
- `--predicate-key`: sequence field. Default: `merged`.
- `--obs-window`: observation history length. Default: `3`.
- `--overwrite-predicates`: comma-separated overwrite predicates. Default: empty.
- `--alpha`: action-model smoothing. Default: `1.0`.
- `--epsilon`: probability floor. Default: `1e-9`.
- `--min-observation-probability`: minimum PPDDL outcome probability considered supported. Default: `0.01`.
- `--require-supported-prefix`: only score steps after a supported prefix. Default: disabled.
- `--allow-global-fallback`: permit global next-action fallback. Default: disabled.
- `--output-csv`: required aggregate metrics output.
- `--per-step-csv`: optional per-step metrics output. Default: `None`.

### 9. Refine a learned PPDDL with Claude (optional)

```bash
python submission_code/refine_ppddl_using_llms.py \
  --domain path/to/domain.ppddl \
  --sequences outputs/aligned_sequences.json \
  --templates predicate_templates/appendectomy/templates.txt \
  --evaluation-templates predicate_templates/appendectomy/template_groundings_dict.json \
  --api-key-file api_key \
  --attempts 3 \
  --output outputs/refined_domain.ppddl
```

Arguments:

- `--domain`: required initial PPDDL domain.
- `--sequences`: required aligned sequences used for train/validation contexts.
- `--templates`: required text prompt/template file.
- `--evaluation-templates`: grounding dictionary JSON. Default: `predicate_templates/appendectomy/template_groundings_dict.json`.
- `--output`: required refined PPDDL output.
- `--refine-effects`: allow effects as well as preconditions to be refined. Default: disabled.
- `--val-split`: validation fraction. Default: `0.1`.
- `--attempts`: LLM attempts per action. Default: `3`.
- `--model`: Anthropic model. Default: `claude-sonnet-4-6`.
- `--api-key-file`: API-key file; otherwise `./api_key` or environment variable. Default: `None`.
- `--target-action`: refine one action only. Default: all eligible actions.
- `--max-degradation`: allowed validation NLL increase. Default: `1.0`.
- `--obs-window`: context window. Default: `3`.
- `--overwrite-predicates`: comma-separated overwrite predicates. Default: empty.
- `--prompt-preconditions-only`: send only the precondition block. Default: disabled.
- `--api-max-retries`: transient API retry count. Default: `5`.
- `--api-backoff-seconds`: initial retry backoff. Default: `2.0`.

### 10. Generate PPDDL directly with Claude (optional)

```bash
python submission_code/llm_ppddl_generation.py \
  --prompt-file path/to/ppddl_prompt.md \
  --api-key-file api_key \
  --output outputs/llm_domain.ppddl
```

Arguments:

- `--prompt-file`: PPDDL prompt markdown. Default: empty path.
- `--extra`: additional prompt instructions. Default: `None`.
- `--model`: Anthropic model. Default: `claude-sonnet-4-6`.
- `--api-key-file`: API key file. Default: `None`.
- `--max-tokens`: maximum generated tokens. Default: `100000`.
- `--temperature`: generation temperature. Default: `0.2`.
- `--output`: PPDDL output path. Default: empty path.
- `--runs`: number of generations. Default: `5`.
- `--max-retries`: transient API retry count. Default: `5`.
- `--retry-backoff`: initial retry delay. Default: `5.0` seconds.
- `--incontext_sequences`: include a random/representative training sequence. Default: disabled.
- `--incontext_sequences_path`: aligned sequence path. Default: `None`.
- `--incontext_sequences_key`: sequence field. Default: `merged`.
- `--cv-json`: folds JSON for in-context selection. Default: `folds.json`.
- `--selector`: `random` or `representative`. Default: `random`. 
- `--fold_idx`: fold used for in-context selection. Default: `None`.

### 11. Generate a note from a sampled sequence (optional)

```bash
python generate_note_from_sequence.py \
  --sequence-file outputs/samples.json \
  --templates predicate_templates/appendectomy/templates.txt \
  --prompt-file prompts/sequence_to_note.md \
  --api-key-file api_key \
  --output outputs/generated_note.txt
```

Arguments:

- `--sequence-file`: sampled sequence JSON. Default: `outputs/generated_notes/sampled_sequences_refined_action_obs.json`.
- `--index`: sample index. Default: `0`.
- `--templates`: template/schema file. Default: `predicate_templates/appendectomy/templates.txt`.
- `--prompt-file`: sequence-to-note prompt. Default: `prompts/sequence_to_note.md`.
- `--model`: Anthropic model. Default: `claude-sonnet-4-6`.
- `--api-key-file`: API-key file. Default: `None`, then `./api_key` is used.
- `--max-tokens`: maximum output tokens. Default: `8000`.
- `--temperature`: optional temperature. Default: `None`.
- `--max-retries`: retry count. Default: `3`.
- `--retry-delay`: retry delay. Default: `2.0` seconds.
- `--output`: generated note path. Default: `outputs/generated_notes/operative_note.txt`.

## File reference

- `ppddl_runtime.py`: shared standard-library PPDDL parser, precondition evaluator, observation transition extractor, and grounded legal-action filter. It has no CLI.
- `learn_data_driven_ppddl.py`: standalone PM4Py-based DFG-to-PPDDL learner.
- `learn_action_predictor_generation.py`: action-only and observation-conditioned next-action model used by sampling.
- `sample_sequences.py`: TADR-constrained sequence generator. It proposes actions probabilistically and then applies grounded PPDDL legality checks.
- `load_and_evaluate_ppddl_obs_actions.py`: TADR-conditioned observation and next-action evaluator.
- `refine_ppddl_using_llms.py`: optional Claude-based precondition/effect refinement with shared-runtime validation.
- `llm_ppddl_generation.py`: optional direct Claude PPDDL generation.
- `create_predicate_groundings.py`: converts operation-note CSV data into raw grounded predicate JSONL using vLLM.
- `create_sequences_from_groundings.py`: cleans raw grounding output into predicate sequences.
- `complete_predicate_sequences.py`: optional vLLM sequence completion.
- `grounding_sequences_alignment.py`: aligns multiple grounding runs using Clingo and writes consensus sequences.
- `generate_note_from_sequence.py`: optional Claude conversion from a generated predicate sequence back to an operative note.
- `alignment_rules.lp`: Clingo rules used by `grounding_sequences_alignment.py`.

