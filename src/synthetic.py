"""Synthetic healthcare corpus: entity registry, clinical documents, FHIR JSON, gold test cases.
All content is fictional and for demonstration only (not medical advice)."""

# canonical_id: (display name, type, aliases incl. brand names / codes, description)
ENTITIES = {
    "RXN:warfarin": ("Warfarin", "Drug", ["warfarin", "coumadin", "jantoven", "rxnorm 11289"], "Vitamin K antagonist anticoagulant with a narrow therapeutic index"),
    "RXN:clarithromycin": ("Clarithromycin", "Drug", ["clarithromycin", "biaxin", "rxnorm 21212"], "Macrolide antibiotic and strong CYP3A4 inhibitor"),
    "RXN:simvastatin": ("Simvastatin", "Drug", ["simvastatin", "zocor", "rxnorm 36567"], "HMG-CoA reductase inhibitor (statin) metabolized by CYP3A4"),
    "RXN:amiodarone": ("Amiodarone", "Drug", ["amiodarone", "pacerone", "rxnorm 703"], "Class III antiarrhythmic with broad enzyme and transporter inhibition"),
    "RXN:rifampin": ("Rifampin", "Drug", ["rifampin", "rifadin", "rxnorm 9384"], "Rifamycin antibiotic and potent enzyme inducer"),
    "RXN:apixaban": ("Apixaban", "Drug", ["apixaban", "eliquis", "rxnorm 1364430"], "Direct oral anticoagulant (factor Xa inhibitor)"),
    "RXN:metformin": ("Metformin", "Drug", ["metformin", "glucophage", "rxnorm 6809"], "First-line biguanide for type 2 diabetes"),
    "RXN:clopidogrel": ("Clopidogrel", "Drug", ["clopidogrel", "plavix", "rxnorm 32968"], "Antiplatelet prodrug activated by CYP2C19"),
    "RXN:omeprazole": ("Omeprazole", "Drug", ["omeprazole", "prilosec", "rxnorm 7646"], "Proton pump inhibitor and CYP2C19 inhibitor"),
    "RXN:digoxin": ("Digoxin", "Drug", ["digoxin", "lanoxin", "rxnorm 3407"], "Cardiac glycoside, P-glycoprotein substrate, renally cleared"),
    "RXN:ciprofloxacin": ("Ciprofloxacin", "Drug", ["ciprofloxacin", "cipro", "rxnorm 2551"], "Fluoroquinolone antibiotic"),
    "RXN:lisinopril": ("Lisinopril", "Drug", ["lisinopril", "zestril", "prinivil", "rxnorm 29046"], "ACE inhibitor for hypertension and heart failure"),
    "RXN:spironolactone": ("Spironolactone", "Drug", ["spironolactone", "aldactone", "rxnorm 9997"], "Potassium-sparing aldosterone antagonist"),
    "RXN:dapagliflozin": ("Dapagliflozin", "Drug", ["dapagliflozin", "farxiga", "rxnorm 1488564"], "SGLT2 inhibitor"),
    "ENZ:CYP3A4": ("CYP3A4", "Enzyme", ["cyp3a4"], "Major hepatic drug-metabolizing cytochrome P450 enzyme"),
    "ENZ:CYP2C9": ("CYP2C9", "Enzyme", ["cyp2c9"], "Cytochrome P450 enzyme metabolizing warfarin"),
    "ENZ:CYP2C19": ("CYP2C19", "Enzyme", ["cyp2c19"], "Cytochrome P450 enzyme activating clopidogrel"),
    "ENZ:PGP": ("P-glycoprotein", "Enzyme", ["p-glycoprotein", "p-gp", "pgp"], "Efflux transporter affecting digoxin disposition"),
    "ICD:N18.3": ("Chronic kidney disease stage 3", "Condition", ["chronic kidney disease stage 3", "ckd stage 3", "n18.3", "ckd 3"], "Moderately reduced eGFR (30-59)"),
    "ICD:N18.4": ("Chronic kidney disease stage 4", "Condition", ["chronic kidney disease stage 4", "ckd stage 4", "n18.4", "ckd 4"], "Severely reduced eGFR (15-29)"),
    "ICD:I48.91": ("Atrial fibrillation", "Condition", ["atrial fibrillation", "afib", "i48.91"], "Irregular atrial rhythm requiring stroke prevention"),
    "ICD:E11.9": ("Type 2 diabetes mellitus", "Condition", ["type 2 diabetes mellitus", "type 2 diabetes", "t2dm", "e11.9"], "Chronic metabolic disorder of glucose regulation"),
    "ICD:I50.9": ("Heart failure", "Condition", ["heart failure", "i50.9"], "Syndrome of impaired cardiac output"),
    "ICD:I10": ("Hypertension", "Condition", ["hypertension", "i10"], "Essential hypertension"),
    "ICD:E87.5": ("Hyperkalemia", "Condition", ["hyperkalemia", "e87.5"], "Elevated serum potassium"),
    "OUT:bleeding": ("Elevated bleeding risk", "Outcome", ["elevated bleeding risk", "bleeding risk"], "Hemorrhagic adverse outcome"),
    "OUT:rhabdo": ("Rhabdomyolysis", "Outcome", ["rhabdomyolysis"], "Skeletal muscle breakdown with renal injury risk"),
    "OUT:lactic": ("Lactic acidosis", "Outcome", ["lactic acidosis"], "Serious metabolic complication"),
    "POL:PA-ANTICOAG-01": ("Anticoagulant Prior Authorization Policy PA-ANTICOAG-01", "Policy", ["pa-anticoag-01", "anticoagulant prior authorization policy"], "Payer prior-authorization rule for DOACs"),
    "POL:PA-SGLT2-02": ("SGLT2 Prior Authorization Policy PA-SGLT2-02", "Policy", ["pa-sglt2-02", "sglt2 prior authorization policy"], "Payer prior-authorization rule for SGLT2 inhibitors"),
    "POL:LAB-MON-05": ("Renal and Electrolyte Monitoring Policy LAB-MON-05", "Policy", ["lab-mon-05", "renal and electrolyte monitoring policy"], "Lab monitoring cadence for K+/creatinine"),
    "POL:INR-CPT85610": ("PT/INR Monitoring Billing Policy (CPT 85610)", "Policy", ["cpt 85610", "pt/inr monitoring policy", "inr monitoring policy"], "Billing policy for prothrombin time / INR monitoring"),
    "CON:PHI": ("Protected Health Information", "Concept", ["protected health information", "phi"], "Individually identifiable health information"),
    "POL:HIPAA-164.514": ("HIPAA De-identification Standard 45 CFR 164.514", "Policy", ["hipaa 164.514", "hipaa de-identification standard", "45 cfr 164.514"], "Safe-harbor and expert-determination de-identification"),
    "POL:DISHA": ("DISHA Digital Health Data Privacy Rule", "Policy", ["disha"], "India digital health data privacy and security framework"),
}

# (document_id, title, [(section header, [sentences])])
DOCUMENTS = [
    ("DOC-DDI-001", "Drug-Drug Interaction Matrix", [
        ("CYP3A4 Interactions", [
            "Clarithromycin (Biaxin) is a strong inhibitor of CYP3A4.",
            "Simvastatin (Zocor) is metabolized primarily by CYP3A4.",
            "Simvastatin carries a risk of rhabdomyolysis at elevated plasma exposure.",
            "Simvastatin is contraindicated with clarithromycin because CYP3A4 inhibition raises statin exposure.",
        ]),
        ("CYP2C9 and Warfarin", [
            "Warfarin (Coumadin) is metabolized primarily by CYP2C9.",
            "Amiodarone (Pacerone) is a strong inhibitor of CYP2C9.",
            "Amiodarone markedly increases exposure to warfarin and requires INR review within one week.",
            "Rifampin (Rifadin) is an inducer of CYP2C9, lowering warfarin effect.",
            "Ciprofloxacin (Cipro) markedly increases exposure to warfarin.",
            "Warfarin carries a risk of elevated bleeding risk when INR is supratherapeutic.",
        ]),
        ("CYP2C19 and Antiplatelets", [
            "Clopidogrel (Plavix) is metabolized primarily by CYP2C19.",
            "Omeprazole (Prilosec) is a strong inhibitor of CYP2C19.",
            "Clopidogrel is contraindicated with omeprazole because activation to the active metabolite is reduced.",
        ]),
        ("Transporter Interactions", [
            "Digoxin (Lanoxin) is metabolized primarily by P-glycoprotein.",
            "Amiodarone is a strong inhibitor of P-glycoprotein.",
            "Amiodarone markedly increases exposure to digoxin, so digoxin dosing must be reduced.",
        ]),
    ]),
    ("DOC-RENAL-002", "Renal Dosing and Contraindication Guide", [
        ("Metformin Renal Rules", [
            "Metformin (Glucophage) requires dose reduction in patients with chronic kidney disease stage 3 (N18.3).",
            "Metformin is contraindicated in patients with chronic kidney disease stage 4 (N18.4).",
            "Metformin carries a risk of lactic acidosis when renal clearance is severely reduced.",
            "Metformin is indicated for type 2 diabetes mellitus (E11.9).",
        ]),
        ("Cardiac and Anticoagulant Renal Rules", [
            "Digoxin requires dose reduction in patients with chronic kidney disease stage 3 (N18.3).",
            "Apixaban (Eliquis) requires dose reduction in patients with chronic kidney disease stage 4 (N18.4) when other criteria are met.",
            "Lisinopril (Zestril) requires dose reduction in patients with chronic kidney disease stage 4 (N18.4).",
            "Dapagliflozin (Farxiga) requires dose reduction in patients with chronic kidney disease stage 3 (N18.3) for glycemic indications.",
        ]),
        ("Electrolyte Risks", [
            "Spironolactone (Aldactone) carries a risk of hyperkalemia (E87.5).",
            "Lisinopril carries a risk of hyperkalemia (E87.5).",
            "Spironolactone requires monitoring per LAB-MON-05.",
            "Hyperkalemia is a recognized complication of chronic kidney disease stage 4.",
        ]),
    ]),
    ("DOC-IND-003", "Clinical Indications and Comorbidities", [
        ("Indications", [
            "Warfarin is indicated for atrial fibrillation (I48.91).",
            "Apixaban is indicated for atrial fibrillation (I48.91).",
            "Lisinopril is indicated for hypertension (I10).",
            "Lisinopril is indicated for heart failure (I50.9).",
            "Dapagliflozin is indicated for type 2 diabetes mellitus (E11.9).",
            "Dapagliflozin is indicated for heart failure (I50.9).",
        ]),
        ("Comorbidity Patterns", [
            "Type 2 diabetes mellitus commonly coexists with chronic kidney disease stage 3.",
            "Hypertension commonly coexists with chronic kidney disease stage 3.",
            "Atrial fibrillation commonly coexists with heart failure.",
        ]),
    ]),
    ("DOC-PA-004", "Payer Prior Authorization and Billing Policies", [
        ("Anticoagulant Authorization", [
            "Apixaban requires prior authorization under PA-ANTICOAG-01.",
            "PA-ANTICOAG-01 step therapy requires trial of warfarin for new starts without a documented contraindication.",
            "Warfarin requires monitoring per CPT 85610 PT/INR monitoring policy.",
        ]),
        ("SGLT2 Authorization", [
            "Dapagliflozin requires prior authorization under PA-SGLT2-02.",
            "PA-SGLT2-02 step therapy requires trial of metformin before approval for type 2 diabetes.",
        ]),
    ]),
    ("DOC-PRIV-005", "HIPAA / DISHA Privacy Manual", [
        ("De-identification", [
            "Protected health information (PHI) must be de-identified under HIPAA 164.514.",
            "Protected health information is governed by DISHA.",
            "Direct identifiers such as names, MRNs, SSNs, phone numbers and dates of birth are PHI and must be redacted before display.",
        ]),
    ]),
]

# FHIR MedicationKnowledge-style resource: parsed to triples directly (structured source).
FHIR_RESOURCES = [{
    "resourceType": "MedicationKnowledge", "id": "MK-ELIQUIS-01",
    "code": {"coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "1364430", "display": "Apixaban"}]},
    "contraindication": [{"display": "chronic kidney disease stage 4", "relation": "DOSE_ADJUST_IN"}],
    "indicationGuideline": [{"display": "atrial fibrillation", "relation": "TREATS"}],
    "administrationGuidelines": [{"display": "PA-ANTICOAG-01", "relation": "REQUIRES_PRIOR_AUTH"}],
}]

# Synthetic encounter note containing FAKE PHI to prove the redaction pipeline works.
PHI_NOTE = ("DOC-ENC-006", "Synthetic Encounter Note", [("Encounter", [
    "Patient John A. Doe, MRN 00482913, SSN 123-45-6789, DOB 04/12/1961, phone 555-201-8890, was prescribed warfarin (Coumadin).",
])])

# Gold evaluation set. hops: 1=single-hop SOP lookup, 2/3 = multi-hop. gold_entities used for Context Recall@K.
TEST_CASES = [
    {"id": "T01", "hops": 1, "q": "Which enzyme primarily metabolizes simvastatin?", "gold": ["ENZ:CYP3A4"], "keywords": ["cyp3a4"]},
    {"id": "T02", "hops": 1, "q": "Which prior authorization policy applies to Eliquis?", "gold": ["POL:PA-ANTICOAG-01"], "keywords": ["pa-anticoag-01"]},
    {"id": "T03", "hops": 1, "q": "Is metformin contraindicated in CKD stage 4?", "gold": ["RXN:metformin", "ICD:N18.4"], "keywords": ["contraindicated"]},
    {"id": "T04", "hops": 1, "q": "What monitoring policy applies to warfarin?", "gold": ["POL:INR-CPT85610"], "keywords": ["85610"]},
    {"id": "T05", "hops": 2, "q": "Why is Zocor contraindicated with Biaxin?", "gold": ["ENZ:CYP3A4", "RXN:clarithromycin", "RXN:simvastatin"], "keywords": ["cyp3a4", "inhibit"]},
    {"id": "T06", "hops": 2, "q": "Why should Plavix not be combined with Prilosec?", "gold": ["ENZ:CYP2C19", "RXN:omeprazole", "RXN:clopidogrel"], "keywords": ["cyp2c19"]},
    {"id": "T07", "hops": 2, "q": "What happens to digoxin exposure when co-prescribed with amiodarone and why?", "gold": ["ENZ:PGP", "RXN:amiodarone", "RXN:digoxin"], "keywords": ["p-glycoprotein", "increase"]},
    {"id": "T08", "hops": 2, "q": "Which drugs raise warfarin exposure and what bleeding outcome is linked to warfarin?", "gold": ["RXN:amiodarone", "RXN:ciprofloxacin", "OUT:bleeding"], "keywords": ["amiodarone", "bleeding"]},
    {"id": "T09", "hops": 3, "q": "A patient with type 2 diabetes and CKD stage 4: what is the metformin safety position and which outcome is the concern?", "gold": ["RXN:metformin", "ICD:N18.4", "OUT:lactic"], "keywords": ["contraindicated", "lactic"]},
    {"id": "T10", "hops": 3, "q": "For a new atrial fibrillation start on Eliquis, what prior authorization rule applies and what step therapy must be tried first?", "gold": ["RXN:apixaban", "POL:PA-ANTICOAG-01", "RXN:warfarin"], "keywords": ["pa-anticoag-01", "warfarin"]},
    {"id": "T11", "hops": 3, "q": "What step therapy applies before Farxiga approval for type 2 diabetes and what renal dose rule exists for CKD stage 3?", "gold": ["POL:PA-SGLT2-02", "RXN:metformin", "ICD:N18.3"], "keywords": ["metformin", "dose"]},
    {"id": "T12", "hops": 3, "q": "How does rifampin affect warfarin through CYP2C9 and what is the downstream monitoring requirement?", "gold": ["RXN:rifampin", "ENZ:CYP2C9", "RXN:warfarin", "POL:INR-CPT85610"], "keywords": ["cyp2c9", "inr"]},
]
