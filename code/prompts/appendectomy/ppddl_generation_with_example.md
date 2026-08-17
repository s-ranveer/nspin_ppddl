# PPDDL Domain Generation Prompt

You are an expert in **PPDDL (Probabilistic Planning Domain Definition Language)** and **surgical workflow modeling**.

Your task is to generate a **complete and valid PPDDL domain definition** from the provided predicate templates and a list of action predicates.

---

## Inputs

### Predicate Templates (with descriptions)

```text
## PATIENT & PRE-OPERATIVE OBSERVATIONS

patient_age(patient_id, age_range)
# Documents patient age category: pediatric, adolescent, adult, elderly

presenting_symptom(patient_id, symptom)
# Records chief complaint or presenting symptom: abdominal_pain, nausea, vomiting, fever, anorexia

symptom_duration(patient_id, duration_category)
# Captures duration of symptoms: acute (<24h), subacute (1-3 days), chronic (>3 days)

vital_sign_abnormal(patient_id, vital_type, severity)
# Documents abnormal vital signs (temperature, heart_rate, blood_pressure, respiratory_rate) with severity: mild, moderate, severe

physical_exam_finding(patient_id, finding_type, location)
# Records physical examination findings (tenderness, rebound, guarding, rigidity, mass) at specific location (RLQ, periumbilical, diffuse, McBurney_point)

diagnostic_sign_present(patient_id, sign_name)
# Documents presence of specific clinical signs: Rovsing, psoas, obturator, rebound_tenderness

prior_surgery(patient_id, surgery_type, timeframe)
# Records previous surgical history (abdominal, laparotomy, laparoscopy) with timeframe: recent, remote, unknown

## DIAGNOSTIC WORKUP

lab_result(patient_id, test_type, result_category)
# Documents laboratory test results (WBC, CRP, neutrophils, urinalysis) as: normal, elevated, decreased

imaging_performed(patient_id, modality, finding)
# Records imaging studies (ultrasound, CT, MRI, X-ray) with findings: appendicitis_confirmed, normal, inconclusive, perforation, abscess

imaging_measurement(imaging_id, parameter, value_category)
# Captures specific imaging measurements (appendix_diameter, wall_thickness, fluid_collection) as: normal, mildly_increased, markedly_increased

## PRE-OPERATIVE ASSESSMENT

diagnosis(patient_id, diagnosis_type)
# Documents pre-operative diagnosis

postop_diagnosis(patient_id, diagnosis_type)
# Documents post-operative diagnosis

risk_assessment(patient_id, risk_category)
# ASA classification

comorbidity_present(patient_id, condition)
# Relevant comorbidities

antibiotic_administered(patient_id, timing, antibiotic_class)
# Antibiotic usage

## OPERATIVE DETAILS

surgical_approach(operation_id, approach_type)
conversion_occurred(operation_id, reason)
incision_made(operation_id, incision_type, location)
port_placement(operation_id, port_size, location)

## INTRAOPERATIVE FINDINGS

appendix_status(operation_id, status_description)
appendix_appearance(operation_id, feature)
appendix_measurement(operation_id, dimension, value_category)
appendix_position(operation_id, anatomical_location)
appendix_location_confirmed(operation_id, location, certainty)
perforation_detected(operation_id, location, size_category)

contamination_present(operation_id, contamination_type, extent)
abscess_identified(operation_id, location, size_category)
adhesions_encountered(operation_id, severity, location)
inflammation_extent(operation_id, extent_category)
associated_pathology(operation_id, pathology_type)
internal_hernia_found(operation_id, location)
alternative_diagnosis_considered(operation_id, diagnosis_type)
bleeding_occurred(operation_id, source, severity)
bowel_injury(operation_id, structure, injury_type)

## OPERATIVE ACTIONS

structure_mobilized(operation_id, structure)
adhesiolysis_performed(operation_id, extent)
adhesiolysis_decision(operation_id, decision, reason)
mesoappendix_divided(operation_id, method)
vessel_controlled(operation_id, vessel, method)

appendix_base_secured(operation_id, method)
appendix_transected(operation_id, method)
stump_treatment(operation_id, treatment_type)
appendix_removed(operation_id, method)

specimen_retrieval(operation_id, technique, bag_used)
extended_resection_performed(operation_id, resection_type, reason)
stapler_used(operation_id, stapler_type, purpose)
anastomosis_created(operation_id, anastomosis_type, technique)

irrigation_performed(operation_id, solution, volume_category)
debridement_performed(operation_id, extent)
hemostasis_achieved(operation_id, method)
drain_placed(operation_id, drain_type, location)

## CLOSURE

fascial_closure(operation_id, technique)
wound_closure(operation_id, layer, method)
wound_management(operation_id, closure_type)
specimen_sent(operation_id, destination)

## POST-OPERATIVE

postop_complication(patient_id, complication_type, timing)
postop_intervention_required(patient_id, intervention_type)
discharge_outcome(patient_id, outcome_category)
```

---

### Action Predicates (ALL must be modeled)

```text
antibiotic_administered
conversion_occurred
incision_made
port_placement
structure_mobilized
adhesiolysis_performed
adhesiolysis_decision
mesoappendix_divided
vessel_controlled
appendix_base_secured
appendix_transected
stump_treatment
appendix_removed
specimen_retrieval
extended_resection_performed
stapler_used
anastomosis_created
irrigation_performed
debridement_performed
hemostasis_achieved
drain_placed
fascial_closure
wound_closure
wound_management
specimen_sent
postop_intervention_required
```

---

### Predicate Groundings (All effects must be grounded or use predicates from preconditions)

```python
grounding_dict = {

    "patient_age": {
        "age_range": ["pediatric", "adolescent", "adult", "elderly"]
    },

    "presenting_symptom": {
        "symptom": ["abdominal_pain", "nausea", "vomiting", "fever", "anorexia"]
    },

    "symptom_duration": {
        "duration_category": ["acute", "subacute", "chronic"]
    },

    "vital_sign_abnormal": {
        "vital_type": ["temperature", "heart_rate", "blood_pressure", "respiratory_rate"],
        "severity": ["mild", "moderate", "severe"]
    },

    "physical_exam_finding": {
        "finding_type": ["tenderness", "rebound", "guarding", "rigidity", "mass"],
        "location": ["RLQ", "periumbilical", "diffuse", "McBurney_point"]
    },

    "diagnostic_sign_present": {
        "sign_name": ["Rovsing", "psoas", "obturator", "rebound_tenderness"]
    },

    "prior_surgery": {
        "surgery_type": ["abdominal", "laparotomy", "laparoscopy"],
        "timeframe": ["recent", "remote", "unknown"]
    },


    "lab_result": {
        "test_type": ["WBC", "CRP", "neutrophils", "urinalysis"],
        "result_category": ["normal", "elevated", "decreased"]
    },

    "imaging_performed": {
        "modality": ["ultrasound", "CT", "MRI", "X-ray"],
        "finding": ["appendicitis_confirmed", "normal", "inconclusive", "perforation", "abscess"]
    },

    "imaging_measurement": {
        "parameter": ["appendix_diameter", "wall_thickness", "fluid_collection"],
        "value_category": ["normal", "mildly_increased", "markedly_increased"]
    },

    "diagnosis": {
        "diagnosis_type": [
            "acute_appendicitis",
            "perforated_appendicitis",
            "appendiceal_abscess",
            "gangrenous_appendicitis",
            "normal"
        ]
    },

    "postop_diagnosis": {
        "diagnosis_type": [
            "acute_appendicitis",
            "perforated_appendicitis",
            "appendiceal_abscess",
            "gangrenous_appendicitis",
            "normal"
        ]
    },

    "risk_assessment": {
        "risk_category": ["ASA_I", "ASA_II", "ASA_III", "ASA_IV"]
    },

    "comorbidity_present": {
        "condition": ["diabetes", "obesity", "pregnancy", "immunosuppression"]
    },

    "antibiotic_administered": {
        "timing": ["preoperative", "intraoperative", "postoperative"],
        "antibiotic_class": ["broad_spectrum", "specific_organism_targeted"]
    },



    "surgical_approach": {
        "approach_type": ["laparoscopic", "open", "converted", "robotic"]
    },

    "conversion_occurred": {
        "reason": [
            "adhesions",
            "perforation",
            "bleeding",
            "poor_visualization",
            "equipment_failure",
            "unable_to_place_port"
        ]
    },

    "incision_made": {
        "incision_type": ["port", "McBurney", "midline", "Lanz", "transverse"],
        "location": ["umbilicus", "RLQ", "suprapubic"]
    },

    "port_placement": {
        "port_size": ["5mm", "10mm", "12mm"],
        "location": ["umbilical", "suprapubic", "RLQ", "LLQ"]
    },


    "appendix_status": {
        "status_description": [
            "normal",
            "inflamed",
            "gangrenous",
            "perforated",
            "necrotic",
            "phlegmonous"
        ]
    },

    "appendix_appearance": {
        "feature": ["erythematous", "edematous", "friable", "covered_fibrin", "purulent"]
    },

    "appendix_measurement": {
        "dimension": ["length", "diameter", "base_diameter"],
        "value_category": ["normal", "enlarged", "markedly_enlarged"]
    },

    "appendix_position": {
        "anatomical_location": [
            "retrocecal",
            "pelvic",
            "subcecal",
            "preileal",
            "postileal"
        ]
    },

    "appendix_location_confirmed": {
        "location": ["retrocecal", "pelvic", "subcecal", "preileal", "postileal"],
        "certainty": ["confirmed", "presumed", "unable_to_determine"]
    },

    "perforation_detected": {
        "location": ["tip", "body", "base"],
        "size_category": ["small", "moderate", "large"]
    },



    "contamination_present": {
        "contamination_type": ["purulent", "fecal", "serous"],
        "extent": ["localized", "diffuse", "abscess_formation"]
    },

    "abscess_identified": {
        "location": ["periappendiceal", "pelvic", "interloop", "subhepatic"],
        "size_category": ["small", "moderate", "large"]
    },

    "adhesions_encountered": {
        "severity": ["mild", "moderate", "dense"],
        "location": ["omental", "bowel", "pelvic", "generalized"]
    },

    "inflammation_extent": {
        "extent_category": ["localized", "regional", "diffuse_peritonitis"]
    },

    "associated_pathology": {
        "pathology_type": ["fecalith", "tumor", "Meckel_diverticulum", "ovarian_pathology"]
    },

    "internal_hernia_found": {
        "location": ["omental", "bowel_loop", "mesenteric"]
    },

    "alternative_diagnosis_considered": {
        "diagnosis_type": ["neoplasm", "abscess", "inflammatory_mass", "other_pathology"]
    },

    "bleeding_occurred": {
        "source": ["mesoappendix", "appendiceal_artery", "vessel_tear", "diffuse"],
        "severity": ["minimal", "moderate", "significant"]
    },

    "bowel_injury": {
        "structure": ["cecum", "small_bowel", "colon"],
        "injury_type": ["serosal_tear", "enterotomy", "thermal_injury"]
    },



    "structure_mobilized": {
        "structure": ["appendix", "cecum", "omentum", "small_bowel"]
    },

    "adhesiolysis_performed": {
        "extent": ["limited", "moderate", "extensive"]
    },

    "adhesiolysis_decision": {
        "decision": ["performed", "deferred", "partial"],
        "reason": ["chronicity", "risk_benefit", "not_affecting_procedure"]
    },

    "mesoappendix_divided": {
        "method": ["electrocautery", "ultrasonic", "clips", "ligatures", "stapler"]
    },

    "vessel_controlled": {
        "vessel": ["appendiceal_artery", "mesoappendix_vessels"],
        "method": ["clips", "ligatures", "cautery", "stapler", "energy_device"]
    },



    "appendix_base_secured": {
        "method": ["endoloop", "stapler", "purse_string", "ligature"]
    },

    "appendix_transected": {
        "method": ["scissors", "scalpel", "stapler", "electrocautery"]
    },

    "stump_treatment": {
        "treatment_type": ["inversion", "cautery", "stapled", "none"]
    },

    "appendix_removed": {
        "method": ["through_port", "trocar", "bag", "enlarged_incision"]
    },

    "specimen_retrieval": {
        "technique": ["direct", "endobag", "wound_protector"],
        "bag_used": ["yes", "no"]
    },

    "extended_resection_performed": {
        "resection_type": [
            "ileal_cecectomy",
            "right_hemicolectomy",
            "partial_colectomy",
            "bowel_resection"
        ],
        "reason": [
            "unable_to_isolate_appendix",
            "neoplasm_concern",
            "extensive_inflammation",
            "ischemia"
        ]
    },

    "stapler_used": {
        "stapler_type": ["GIA", "TA", "linear_cutter", "circular"],
        "purpose": ["bowel_division", "anastomosis", "closure"]
    },

    "anastomosis_created": {
        "anastomosis_type": [
            "ileocolic",
            "ileoileal",
            "colocolic",
            "side_to_side",
            "end_to_end"
        ],
        "technique": ["stapled", "hand_sewn", "combined"]
    },


    "irrigation_performed": {
        "solution": ["saline", "antibiotic_solution"],
        "volume_category": ["minimal", "moderate", "copious"]
    },

    "debridement_performed": {
        "extent": ["limited", "moderate", "extensive"]
    },

    "hemostasis_achieved": {
        "method": ["cautery", "pressure", "clips", "suture", "packing"]
    },

    "drain_placed": {
        "drain_type": ["Jackson-Pratt", "Penrose", "Blake", "suction"],
        "location": ["RLQ", "pelvis", "periappendiceal"]
    },


    "fascial_closure": {
        "technique": ["suture", "none_required"]
    },

    "wound_closure": {
        "layer": ["skin", "subcutaneous", "fascia"],
        "method": ["suture", "staples", "glue", "steri_strips"]
    },

    "wound_management": {
        "closure_type": ["primary", "delayed_primary", "packed_open", "negative_pressure"]
    },

    "specimen_sent": {
        "destination": ["pathology", "microbiology", "both"]
    },

    "estimated_blood_loss": {
        "volume_category": ["minimal", "moderate", "significant"]
    },

    "operative_duration": {
        "duration_category": ["short", "standard", "prolonged"]
    },

    "postop_complication": {
        "complication_type": ["infection", "ileus", "bleeding", "abscess", "wound_dehiscence"],
        "timing": ["immediate", "early", "late"]
    },

    "postop_intervention_required": {
        "intervention_type": [
            "antibiotics_extended",
            "drainage",
            "reoperation",
            "ICU_admission"
        ]
    },

    "discharge_outcome": {
        "outcome_category": ["routine", "delayed", "transfer", "readmission"]
    },

    "finding_led_to_action": {},

    "complication_required_action": {},

    "temporal_sequence": {
        "relation": ["before", "after", "during", "caused_by"]
    }
}

```
---

## Sample Sequence which needs to be grounded (the argument for patient id is removed)

```text
<INSERT_SAMPLE_SEQUENCE_HERE>
```
---

## Critical Modeling Instructions

### General Rules

* Generate **ONLY a PPDDL domain file**
* Follow strict **PPDDL syntax**
* Do NOT include explanations or comments
* Do NOT include or model IDs (patient_id, operation_id, event IDs)
* Treat predicates as logical relations
* Include a `done_<action>` predicate for every action effect
---

## Predicate Handling

* Convert all templates into PPDDL predicates
* **Ignore identifier arguments (patient_id, operation_id, imaging_id, etc.)**

### Example

```text
patient_age(patient_id, age_range)
→ (patient_age ?age - age_range)
```

* Infer and define types as needed

---

## Action Construction (STRICT REQUIREMENT)

* You MUST generate an action model for **EVERY action predicate listed**
* Do NOT omit any action
* Total number of actions in output MUST equal the number of provided action predicates

For each action:

```lisp
(:action <action-name>
  :parameters (...)
  :precondition (...)
  :effect (... probabilistic ...)
)
```

Add next-action control predicates:

* Include `(done_<action>)` in `:predicates` for every action.
* Every probabilistic outcome MUST include (done_<current-action>). Therefore it must be set as :

```lisp
; REQUIRED CONTROL PREDICATES
(:predicates
  (done_<action1>)
  (done_<action2>)
  ...
)

; REQUIRED STRUCTURE FOR EVERY ACTION
(:action <action-name>
  :parameters (...)
  :precondition (and ...)
  :effect (probabilistic
    p1 (and (done_<action-name>) ...)
    p2 (and (done_<action-name>) ...)
  )
)
```

### Evaluator Contract (MUST FOLLOW)

The evaluation extracts next-action transitions only from probabilistic outcomes that
include `(done_<next-action>)` with a **concrete action name** (no variables like `?next`).
Therefore:
* Each outcome must include `(done_<current-action>)`.

---

## Effect Grounding Requirement (STRICT REQUIREMENT)

* **All effects must be fully grounded**.
* Effects must NOT introduce new variables beyond those defined in `:parameters`
* Every predicate inside `:effect` must use only parameters from the action preconditions or should be fully grounded
* For observation-generative effects, do **not** include the executed action predicate itself (e.g. `(incision_made ...)`) as part of the probabilistic outcome. Effects should contain only post-action observation facts plus required control predicates such as `(done_<action>)`.
* Do NOT use existential, universal, or implicitly introduced variables in effects
* Do NOT create effects that depend on unnamed or inferred entities

---

## Handling Noisy & Incomplete Data

* Data is noisy and incomplete

* Use minimal preconditions

* Avoid over-constraining

* When uncertain, use:

```lisp
(probabilistic
  p1 effect1
  p2 effect2
)
```

---

## Probabilistic Modeling

Include:

```lisp
(:requirements :strips :typing :probabilistic-effects)
```

## Constraints

* All variables must appear in parameters
* No undefined predicates
* No free variables
* Maintain consistent naming
* Effects must strictly reference only declared parameters

---

## Output Requirements

* Output ONLY the PPDDL domain
* No explanations
* Must include ALL actions

---

## Output Format

```lisp
(define (domain surgical_appendectomy)
  (:requirements :strips :typing :probabilistic-effects)

  (:types ...)

  (:predicates ...)

  (:action ...)
)
```

---

## Additional Guidance

* Use predicate descriptions to infer semantics and groundings
* Prefer generalizable models
* Model realistic surgical uncertainty
* Ensure planner compatibility

---
