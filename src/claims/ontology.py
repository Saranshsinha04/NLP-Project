"""Clinical ontology, plain-language synonyms, modifiers, and assertion cues."""

from __future__ import annotations

import re


# Canonical finding key -> (human-readable canonical label, list of regex phrases
# matching both radiology jargon and plain-language equivalents).
FINDING_ONTOLOGY: dict[str, tuple[str, list[str]]] = {
    "acute_cardiopulmonary_abnormality": (
        "acute cardiopulmonary abnormality",
        [
            r"acute(?: radiographic| visualized)? cardiopulmonary (?:abnormalit(?:y|ies)|disease|process|findings?)",
            r"active cardiopulmonary disease",
            r"acute intrathoracic (?:abnormality|process)",
            r"sudden heart or lung problems?",
            r"sudden (?:heart or lung|chest|bone, heart, or lung) (?:abnormalit(?:y|ies)|problems?)",
            r"sudden chest abnormality",
        ],
    ),
    "acute_osseous_abnormality": (
        "acute osseous abnormality",
        [
            r"acute osseous abnormalit(?:y|ies)",
            r"acute bony abnormality",
            r"sudden bone (?:injury or )?(?:abnormality|problems?)",
        ],
    ),
    "focal_consolidation": (
        "focal consolidation",
        [
            r"focal airspace consolidation",
            r"focal consolidation",
            r"lobar consolidation",
            r"airspace consolidation",
            r"consolidation",
            r"localized lung (?:fluid or infection|infection or fluid|consolidation)",
            r"localized consolidation",
            r"localized area of (?:fluid or infection|dense lung tissue or fluid)(?: in the lungs?)?",
            r"fluid or infection filling part of the lung",
        ],
    ),
    "airspace_disease": (
        "airspace opacity / disease",
        [
            r"focal airspace disease",
            r"focal airspace opacit(?:y|ies)",
            r"airspace disease",
            r"airspace opacit(?:y|ies)",
            r"pulmonary opacit(?:y|ies)",
            r"lung opacit(?:y|ies)",
            r"opacification",
            r"opacit(?:y|ies)",
            r"cloudy areas?(?: in the lung(?: air spaces|s)?)?",
            r"area of lung infection or fluid",
        ],
    ),
    "pneumonia": (
        "pneumonia / infiltrate",
        [
            r"pneumonia",
            r"pulmonary infiltrate",
            r"infiltrates?",
            r"lung infection",
            r"cloudy patch(?:es)? of fluid or infection",
        ],
    ),
    "pleural_effusion": (
        "pleural effusion",
        [
            r"pleural effusions?",
            r"effusions?",
            r"extra fluid around the lungs?",
            r"fluid around the lungs?",
        ],
    ),
    "pneumothorax": (
        "pneumothorax",
        [
            r"tension pneumothorax",
            r"pneumothorax",
            r"collapsed lung",
            r"air trapped(?: under pressure)? outside the lung",
        ],
    ),
    "cardiomegaly": (
        "cardiomegaly",
        [
            r"cardiomegaly",
            r"cardiac enlargement",
            r"enlarged heart",
            r"enlargement of the heart",
            r"heart enlargement",
            r"heart(?: size)? (?:is|appears|remains)(?: [a-z]+){0,2} enlarged",
        ],
    ),
    "atelectasis": (
        "atelectasis",
        [
            r"bibasilar atelectasis",
            r"basilar atelectasis",
            r"subsegmental atelectasis",
            r"discoid atelectasis",
            r"plate-like atelectasis",
            r"linear atelectasis",
            r"patchy atelectasis",
            r"atelectasis",
            r"partial (?:lung )?collapse(?: or under-inflation| or incomplete inflation)?",
        ],
    ),
    "pulmonary_edema": (
        "pulmonary edema",
        [
            r"pulmonary edema",
            r"interstitial edema",
            r"(?<!soft tissue )(?<!peripheral )edema",
            r"fluid buildup (?:inside|in) the lungs?",
        ],
    ),
    "vascular_congestion": (
        "pulmonary vascular congestion",
        [
            r"pulmonary vascular congestion",
            r"pulmonary venous congestion",
            r"vascular congestion",
            r"pulmonary venous hypertension",
            r"cephalization",
            r"backup of blood in the lung (?:vessels|veins)",
            r"extra blood fullness in the lung vessels",
        ],
    ),
    "interstitial_prominence": (
        "interstitial prominence",
        [
            r"interstitial prominence",
            r"interstitial markings",
            r"perihilar prominence",
            r"perihilar markings",
            r"bronchovascular markings",
            r"supportive (?:lung |tissue )?(?:markings|lines)(?: in the lungs?)?",
            r"markings near the center of the lungs",
        ],
    ),
    "pulmonary_nodule": (
        "pulmonary nodule",
        [
            r"pulmonary nodules?",
            r"lung nodules?",
            r"nodular opacit(?:y|ies)",
            r"nodules?",
            r"small round spots? in the lungs?",
            r"small round cloudy spot",
        ],
    ),
    "pulmonary_mass": (
        "pulmonary mass",
        [
            r"pulmonary mass",
            r"lung mass",
            r"solid growth or mass in the lung",
        ],
    ),
    "calcified_granuloma": (
        "calcified granuloma",
        [
            r"calcified granulomas?",
            r"granulomas?",
            r"small healed(?: calcified)? spots?",
        ],
    ),
    "emphysema_copd": (
        "emphysema / hyperinflation",
        [
            r"chronic obstructive pulmonary disease",
            r"copd",
            r"emphysema",
            r"hyperinflation",
            r"hyperexpansion",
            r"lungs? (?:are )?hyperinflated",
            r"lungs?(?: are| look)?(?: [a-z]+)? over-expanded",
            r"damaged air sacs in the lungs",
            r"over-expanded lungs",
            r"over-expanded",
        ],
    ),
    "low_lung_volumes": (
        "low lung volumes",
        [
            r"low lung volumes?",
            r"hypoinflation",
            r"lungs? (?:are )?hypoinflated",
            r"reduced air volume in the lungs",
            r"under-inflated lungs",
        ],
    ),
    "fibrosis_scarring": (
        "scarring / fibrosis",
        [
            r"pleural scarring",
            r"scarring",
            r"scar tissue",
            r"fibrosis",
        ],
    ),
    "pleural_thickening": (
        "pleural thickening",
        [
            r"pleural thickening",
            r"thickening of the lining around the lung",
        ],
    ),
    "costophrenic_blunting": (
        "costophrenic angle blunting",
        [
            r"costophrenic angle blunting",
            r"blunting of the costophrenic angles?",
            r"rounding or fluid in the lower corner of the lung space",
        ],
    ),
    "lymphadenopathy": (
        "lymphadenopathy",
        [
            r"hilar lymphadenopathy",
            r"hilar adenopathy",
            r"lymphadenopathy",
            r"adenopathy",
            r"(?:swollen|enlarged) lymph nodes",
        ],
    ),
    "mediastinal_widening": (
        "mediastinal widening",
        [
            r"mediastinal widening",
            r"widening of the central chest space",
        ],
    ),
    "pericardial_effusion": (
        "pericardial effusion",
        [
            r"pericardial effusion",
            r"fluid around the heart",
        ],
    ),
    "hiatal_hernia": (
        "hiatal hernia",
        [
            r"hiatal hernia",
            r"stomach pushing slightly upward through the diaphragm",
        ],
    ),
    "elevated_hemidiaphragm": (
        "elevated hemidiaphragm",
        [
            r"elevated (?:right |left )?hemidiaphragm",
            r"eventration",
            r"breathing muscle sitting higher",
        ],
    ),
    "subdiaphragmatic_free_air": (
        "subdiaphragmatic free air",
        [
            r"free air under the diaphragm",
            r"subdiaphragmatic free air",
            r"pneumoperitoneum",
            r"abnormal air pocket beneath the breathing muscle",
        ],
    ),
    "aortic_calcification": (
        "aortic calcification",
        [
            r"aortic atherosclerotic(?: vascular)? calcifications?",
            r"atherosclerotic calcifications?",
            r"aortic calcifications?",
            r"calcium (?:buildup|deposits?) in (?:the main chest artery|blood vessel walls)",
        ],
    ),
    "tortuous_aorta": (
        "tortuous / ectatic aorta",
        [
            r"tortuous(?: thoracic)? aorta",
            r"ectatic aorta",
            r"unfolded aorta",
            r"winding or curved main chest artery",
            r"widened (?:curve of the )?main chest artery",
        ],
    ),
    "degenerative_spine_changes": (
        "degenerative spine changes",
        [
            r"degenerative disc disease",
            r"(?<!midfoot )(?<!ankle )(?<!knee )(?<!hip )(?<!shoulder )(?<!wrist )(?<!foot )degenerative changes",
            r"spondylosis",
            r"wear-and-tear changes(?! in the (?:midfoot|ankle|knee|hip|shoulder|wrist|foot))",
        ],
    ),
    "osteophytes": (
        "osteophytes",
        [
            r"osteophytes?",
            r"small bone spurs?",
        ],
    ),
    "rib_fracture": (
        "rib / acute fracture",
        [
            r"acute rib fractures?",
            r"rib fractures?",
            r"displaced fractures?",
            r"acute fractures?",
            r"fractures?",
            r"(?:new )?broken (?:rib|bone)",
        ],
    ),
    "compression_fracture": (
        "vertebral compression deformity",
        [
            r"compression fractures?",
            r"compression deformit(?:y|ies)",
            r"wedge deformit(?:y|ies)",
            r"(?:collapsed|flattened|wedged).*spine bone",
        ],
    ),
    "scoliosis": (
        "scoliosis",
        [
            r"scoliosis",
            r"sideways curve of the spine",
        ],
    ),
    "kyphosis": (
        "kyphosis",
        [
            r"kyphosis",
            r"forward rounding of the upper spine",
        ],
    ),
    "sternotomy_wires": (
        "sternotomy wires",
        [
            r"median sternotomy wires",
            r"sternotomy wires",
            r"median sternotomy",
            r"metal wires in the breastbone",
        ],
    ),
    "surgical_clips": (
        "surgical clips",
        [
            r"cholecystectomy clips",
            r"surgical clips",
            r"small metal clips from prior",
        ],
    ),
    "pacemaker_device": (
        "pacemaker / defibrillator",
        [
            r"pacemaker",
            r"defibrillator",
        ],
    ),
    "indwelling_line_or_tube": (
        "indwelling line or tube",
        [
            r"endotracheal tube",
            r"nasogastric tube",
            r"central venous catheter",
            r"picc line",
            r"port-a-cath",
            r"chest tube",
            r"breathing tube",
            r"central vein iv line",
            r"drainage tube",
        ],
    ),
    # Normal / unremarkable baseline findings (polarity='negative' abnormality / normal state)
    "normal_lungs": (
        "normal / clear lungs",
        [
            r"(?:both )?lungs (?:are|look|appear) clear(?: bilaterally)?",
            r"clear lungs",
            r"lungs (?:are )?well expanded",
            r"lungs (?:are )?well inflated",
            r"normal lung parenchyma",
        ],
    ),
    "normal_cardiac_mediastinal": (
        "normal heart and mediastinal contour",
        [
            r"cardiomediastinal silhouette (?:is )?(?:within normal limits|unremarkable|normal|abnormal)",
            r"outline of the heart and central chest structures (?:looks|is) (?:normal|abnormal)",
            r"heart size(?: and mediastinal contour)? (?:is |are )?(?:within normal limits|normal|unremarkable|abnormal)",
            r"cardiac silhouette (?:is )?(?:normal|unremarkable|within normal limits|abnormal)",
            r"mediastinal contours? (?:is |are )?(?:normal|unremarkable|within normal limits|abnormal)",
        ],
    ),
    "normal_vasculature": (
        "normal pulmonary vasculature",
        [
            r"pulmonary vasculature is (?:normal|unremarkable|within normal limits)",
            r"lung blood vessels look normal",
        ],
    ),
    "normal_costophrenic_angles": (
        "clear costophrenic angles",
        [
            r"costophrenic angles? (?:is|are) (?:sharp|clear|normal)",
            r"lower corners of the lung spaces look (?:sharp and )?clear",
        ],
    ),
    "normal_bones": (
        "intact chest bones",
        [
            r"osseous structures are (?:intact|unremarkable|normal)",
            r"visible chest bones look intact",
            r"bony thorax is (?:intact|unremarkable|normal)",
        ],
    ),
    "no_interval_change": (
        "no interval change",
        [
            r"no interval change",
            r"no significant interval change",
            r"no acute change",
            r"no change since the prior exam",
            r"unchanged from prior",
        ],
    ),
    "mucosal_thickening": (
        "mucosal thickening",
        [
            r"mucosal thickening",
            r"sinus mucosal thickening",
        ],
    ),
    "sinus_fluid_level": (
        "sinus fluid levels",
        [
            r"air[\s-]?fluid levels?",
            r"fluid levels?",
        ],
    ),
    "obstructive_sinus_pathology": (
        "obstructive sinus pathology",
        [
            r"obstructive pathology",
            r"sinus obstruction",
            r"ostial (?:obstruction|narrowing)",
        ],
    ),
    "patent_ostia": (
        "patent sinus ostia",
        [
            r"ostia (?:appear |are )?(?:bilaterally )?patent",
            r"patent (?:sinus )?ostia",
        ],
    ),
    "normal_paranasal_sinuses": (
        "unremarkable paranasal sinuses",
        [
            r"unremarkable ct evaluation of the paranasal sinuses",
            r"(?:paranasal|maxillary|frontal|sphenoid) sinuses (?:appear |are )?(?:unremarkable|clear|normal)",
            r"(?:ethmoid air cells|turbinates|uncinate processes) (?:appear |are )?(?:unremarkable|clear|normal)",
        ],
    ),
    "midline_nasal_septum": (
        "midline nasal septum",
        [
            r"midline nasal septum",
            r"nasal septum is midline",
        ],
    ),
    "sinus_recess_disease": (
        "sinus recess pathology",
        [
            r"(?:anterior|posterior) recess (?:region )?(?:shows (?:no )?)?pathology",
            r"disease in the hiatus semi[\s-]?lunaris",
            r"hiatus semi[\s-]?lunaris disease",
        ],
    ),
    "sinusitis": (
        "sinusitis",
        [
            r"sinusitis",
            r"rhinosinusitis",
        ],
    ),
}


# Canonical findings that represent positive normal states rather than pathology.
# Wait: for "lungs are clear" / "heart size is normal", polarity="positive" means
# the normal state IS present, OR let's document clearly:
# - Pathological findings negated ("No focal consolidation") -> polarity="negative", certainty="definite"
# - Positive normal-anatomy observations ("Lungs are clear") -> polarity="positive", certainty="definite",
#   finding="normal / clear lungs" (so any omission or negation like "lungs are not clear" is detectable!).
NORMAL_STATE_KEYS: set[str] = {
    "normal_lungs",
    "normal_cardiac_mediastinal",
    "normal_vasculature",
    "normal_costophrenic_angles",
    "normal_bones",
    "patent_ostia",
    "normal_paranasal_sinuses",
    "midline_nasal_septum",
}


ANATOMICAL_LOCATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (label, re.compile(r"\b" + pattern + r"\b", re.IGNORECASE))
    for label, pattern in [
        ("right upper lobe", r"(?:right upper lobe|upper part of the right lung|rul)"),
        ("right middle lobe", r"(?:right middle lobe|middle part of the right lung|rml)"),
        ("right lower lobe", r"(?:right lower lobe|lower part of the right lung|rll)"),
        ("left upper lobe", r"(?:left upper lobe|upper part of the left lung|lul)"),
        ("left lower lobe", r"(?:left lower lobe|lower part of the left lung|lll)"),
        ("lingula", r"lingula"),
        ("bilateral lung bases", r"(?:bibasilar|bilateral lung bases|both lung bases|bottom of both lungs)"),
        ("right lung base", r"(?:right (?:lung )?base|right basilar)"),
        ("left lung base", r"(?:left (?:lung )?base|left basilar)"),
        ("lung bases", r"(?:lung bases?|basilar|bottom parts? of the lungs?)"),
        ("lung apices", r"(?:lung apices|lung apex|apical|top parts? of the lungs?)"),
        ("perihilar", r"(?:perihilar|hilar|center of the lungs|lung roots)"),
        ("retrocardiac", r"(?:retrocardiac|behind the heart)"),
        ("bilateral", r"(?:bilaterally|bilateral|both lungs|both sides|on both sides)"),
        ("right lung / right side", r"(?:right-sided|right lung|right hemithorax|right pleural|on the right(?: side)?)"),
        ("left lung / left side", r"(?:left-sided|left lung|left hemithorax|left pleural|on the left(?: side)?)"),
        ("heart / pericardium", r"(?:cardiomediastinal|cardiac|pericardial|heart)"),
        ("mediastinum", r"(?:mediastinal|mediastinum|central chest)"),
        ("pleura", r"(?:pleural|costophrenic|around the lungs?)"),
        ("thoracic aorta", r"(?:thoracic aorta|aortic arch|aortic|aorta|main chest artery)"),
        ("thoracic spine", r"(?:thoracic spine|vertebral|spine)"),
        ("diaphragm", r"(?:hemidiaphragms?|diaphragms?|subdiaphragmatic|breathing muscle)"),
        ("chest bones / ribs", r"(?:osseous|bony thorax|ribs?|sternum|sternotomy|breastbone|clavicle|chest bones)"),
        ("lungs", r"(?:pulmonary|lungs?|airspaces?)"),
        ("maxillary sinuses", r"(?:maxillary sinuses?)"),
        ("ethmoid air cells", r"(?:ethmoid air cells?)"),
        ("frontal sinuses", r"(?:frontal sinuses?)"),
        ("sphenoid sinuses", r"(?:sphenoid sinuses?)"),
        ("nasal septum / cavity", r"(?:nasal septum|nasal cavity|turbinates)"),
        ("sinus ostia", r"(?:ostia|uncinate processes?|hiatus semi[\s-]?lunaris)"),
        ("paranasal sinuses", r"(?:paranasal sinuses?)"),
    ]
]


SEVERITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (label, re.compile(r"\b" + pattern + r"\b", re.IGNORECASE))
    for label, pattern in [
        ("mild-to-moderate", r"mild[\s-]+to[\s-]+moderate"),
        ("moderate-to-severe", r"moderate[\s-]+to[\s-]+severe"),
        ("minimal", r"(?:minimal|trace)"),
        ("mild", r"mild"),
        ("moderate", r"moderate"),
        ("severe", r"(?:severe|marked|extensive)"),
        ("small", r"(?:small|tiny|minor)"),
        ("large", r"(?:large|massive)"),
        ("subtle", r"subtle"),
        ("chronic", r"chronic"),
        ("acute", r"acute"),
    ]
]


NEGATION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:no\s+evidence\s+of|no\s+signs?\s+of|negative\s+for|free\s+of|clear\s+of|"
        r"ruled\s+out|without|absent|absence\s+of|there\s+(?:is|are)\s+no|"
        r"no\s+definite|no\s+significant|no\s+acute|no)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:not\s+seen|not\s+identified|not\s+visible|not\s+present|resolved)\b", re.IGNORECASE),
]


UNCERTAIN_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:cannot\s+be\s+excluded|cannot\s+exclude|cannot\s+be\s+ruled\s+out|"
        r"cannot\s+rule\s+out|not\s+(?:entirely\s+|completely\s+)?excluded|questionable|equivocal|indeterminate|"
        r"borderline|unclear|versus|vs\.?|differential\s+diagnosis|"
        r"differential\s+includes|less\s+likely)\b",
        re.IGNORECASE,
    ),
]


POSSIBLE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:possible|possibly|may\s+represent|could\s+represent|may\s+indicate|"
        r"could\s+indicate|may\s+suggest|might\s+suggest|could\s+fit|may\s+fit|"
        r"matching|matches|may\s+be|might\s+be|could\s+be|probable|probably|likely|"
        r"suspicious\s+for|concerning\s+for|raises\s+concern\s+for|suggestive\s+of|"
        r"suggests|compatible\s+with|consistent\s+with|favored|"
        r"which\s+may\s+point\s+to|appear\s+to\s+be)\b",
        re.IGNORECASE,
    ),
]
