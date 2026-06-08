import json
import os
import argparse
import glob
import re
import sys


SECTION_HEADER_RE = re.compile(
    r'(?im)^\s*[A-Z][A-Z0-9 /_\-\(\)]{1,80}:\s*.*$'
)


def normalize_whitespace(text):
    if text is None:
        return None
    text = re.sub(r'\s+', ' ', str(text)).strip()
    return text if text else None


def _strip_section_header(text):
    if text is None:
        return None
    return re.sub(
        r'(?is)^\s*[A-Z0-9 /_\-\(\)]+:\s*',
        '',
        text,
        count=1,
    ).strip()


def _split_paragraphs(text):
    if not text:
        return []
    return [p.strip() for p in re.split(r'\n\s*\n+', text) if p.strip()]


def _split_sentences(text):
    if not text:
        return []
    chunks = []
    for paragraph in _split_paragraphs(text):
        chunks.extend(
            s.strip()
            for s in re.split(r'(?<=[.!?])\s+(?=[A-Z*])', paragraph)
            if s.strip()
        )
    return chunks


def _join_text(parts):
    cleaned = [normalize_whitespace(part) for part in parts if normalize_whitespace(part)]
    return ' '.join(cleaned) if cleaned else None


def _extract_sentences(text, pattern):
    regex = re.compile(pattern, re.IGNORECASE)
    return [sentence for sentence in _split_sentences(text) if regex.search(sentence)]


def _without_exact_spans(text, spans):
    if not text:
        return text
    cleaned = text
    for span in spans:
        if span:
            cleaned = cleaned.replace(span, ' ')
    return cleaned


def _extract_section_by_headers(text, header_patterns):
    if not text:
        return None
    header_re = re.compile(
        r'(?im)^\s*(?:' + '|'.join(header_patterns) + r')\s*:\s*(.*)$'
    )
    matches = list(header_re.finditer(text))
    if not matches:
        return None

    parts = []
    all_headers = list(SECTION_HEADER_RE.finditer(text))
    for match in matches:
        next_header_starts = [
            header.start()
            for header in all_headers
            if header.start() > match.start()
        ]
        end = min(next_header_starts) if next_header_starts else len(text)
        inline_text = match.group(1).strip()
        section_text = text[match.end():end].strip()
        combined = '\n'.join([p for p in [inline_text, section_text] if p])
        if combined:
            parts.append(combined)

    return _join_text(parts)


def extract_reviewer_attestation(text):
    """Extract administrative reviewer/attending text so it does not become EEG finding content."""
    if not text:
        return None
    patterns = [
        r'\bI,\s*Dr\.\s*.*?(?:agree.*?documented|reviewed.*?study|reviewed.*?report|interpretation as documented)\.',
        r'\bI\s+have\s+reviewed\s+.*?(?:agree|documented)\.',
        r'\b(?:Attending|Reviewer)\s+attestation\s*:.*?(?:\.|$)',
    ]
    matches = []
    for pattern in patterns:
        matches.extend(re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL))
    return _join_text(matches)


def _remove_reviewer_attestation(text):
    attestation = extract_reviewer_attestation(text)
    return _without_exact_spans(text, [attestation]).strip() if text else text


def split_impression_from_details(eeg_text):
    """Separate final clinical impression from descriptive EEG body using headers first, then conservative cue sentences."""
    if not eeg_text:
        return None, None

    eeg_text = _remove_reviewer_attestation(eeg_text)
    explicit_impression = _extract_section_by_headers(
        eeg_text,
        [
            r'IMPRESSION',
            r'INTERPRETATION',
            r'IMPRESSION\s*/\s*INTERPRETATION',
            r'IMPRESSION\s+AND\s+INTERPRETATION',
        ],
    )
    if explicit_impression:
        header_re = re.compile(
            r'(?im)^\s*(?:IMPRESSION|INTERPRETATION|IMPRESSION\s*/\s*INTERPRETATION|IMPRESSION\s+AND\s+INTERPRETATION)\s*:'
        )
        match = header_re.search(eeg_text)
        details = eeg_text[:match.start()].strip() if match else eeg_text
        return normalize_whitespace(details), explicit_impression

    sentences = _split_sentences(eeg_text)
    impression_start = None
    impression_cue = re.compile(
        r'\b(?:this|the)\s+(?:routine\s+|ambulatory\s+|video\s+|portable\s+)?eeg\b.*?'
        r'(?:within normal limits|normal|abnormal|focal|epileptiform|seizure|encephalopathy)',
        re.IGNORECASE,
    )
    secondary_cue = re.compile(
        r'\b(?:there are|there is|no definite|no evidence of|compared to|no prior eegs?)\b.*?'
        r'(?:focal|epileptiform|seizure|comparison|prior eeg|abnormalit)',
        re.IGNORECASE,
    )

    for idx, sentence in enumerate(sentences):
        if impression_cue.search(sentence):
            impression_start = idx
            break
    if impression_start is None:
        for idx, sentence in enumerate(sentences):
            if secondary_cue.search(sentence):
                impression_start = idx
                break

    if impression_start is None:
        return normalize_whitespace(eeg_text), None

    details = _join_text(sentences[:impression_start])
    impression = _join_text(sentences[impression_start:])
    return details, impression


def extract_activation_procedures(eeg_text):
    hyperventilation = _join_text(_extract_sentences(eeg_text, r'\bhyperventilation\b'))
    photic_stimulation = _join_text(_extract_sentences(eeg_text, r'\bphotic(?: stimulation)?\b'))
    return {
        'hyperventilation': hyperventilation,
        'photic_stimulation': photic_stimulation,
    }


def extract_ekg(eeg_text):
    return _join_text(_extract_sentences(eeg_text, r'\b(?:EKG|ECG)\b'))


def extract_drowsiness_sleep(eeg_text):
    return _join_text(
        _extract_sentences(
            eeg_text,
            r'\b(?:drows\w*|sleep|stage\s*(?:ii|2)|N1|N2|N3|REM)\b',
        )
    )


def extract_background_activity(eeg_text):
    if not eeg_text:
        return None

    background_patterns = re.compile(
        r'\b(?:background|posterior|alpha|beta|organization|organised|reactiv|rhythm|PDR|awake|waking)\b',
        re.IGNORECASE,
    )
    stop_patterns = re.compile(
        r'\b(?:drows\w*|sleep|hyperventilation|photic|EKG|ECG)\b',
        re.IGNORECASE,
    )

    paragraphs = _split_paragraphs(eeg_text)
    matched_paragraphs = [
        paragraph
        for paragraph in paragraphs
        if background_patterns.search(paragraph) and not stop_patterns.search(paragraph)
    ]
    if matched_paragraphs:
        return _join_text(matched_paragraphs)

    return _join_text(
        sentence
        for sentence in _split_sentences(eeg_text)
        if background_patterns.search(sentence) and not stop_patterns.search(sentence)
    )


def _extract_comparison(text):
    return _join_text(
        _extract_sentences(
            text,
            r'\b(?:comparison|compared to|prior EEG|prior EEGs|previous EEG|no prior)\b',
        )
    )


def _extract_overall_result(impression_text):
    return _join_text(
        _extract_sentences(
            impression_text,
            r'\b(?:within normal limits|normal EEG|normal study|abnormal EEG|abnormal study|is abnormal|is normal)\b',
        )
    )


def _extract_impression_finding(impression_text, finding_name):
    return _join_text(_extract_sentences(impression_text, rf'\b{finding_name}\b'))


def _first_legacy_section_text(existing_extractions, group_name, section_names):
    sections = existing_extractions.get(group_name, {}).get(
        'EEG_sections' if group_name == 'EEG_section_llm_extractions' else 'CLINICAL_sections',
        [],
    )
    section_names = {name.lower() for name in section_names}
    parts = [
        section.get('section_text')
        for section in sections
        if section.get('section_name', '').lower() in section_names
    ]
    return '\n\n'.join(part for part in parts if part)


def _all_legacy_section_text(existing_extractions, group_name):
    sections = existing_extractions.get(group_name, {}).get(
        'EEG_sections' if group_name == 'EEG_section_llm_extractions' else 'CLINICAL_sections',
        [],
    )
    return '\n\n'.join(section.get('section_text', '') for section in sections if section.get('section_text'))


def extract_clinical_context(history_text, note_text=None):
    clinical_source = _strip_section_header(history_text or '') or ''
    note_source = note_text or clinical_source

    medications = _extract_section_by_headers(note_source, [r'MEDICATIONS?', r'CURRENT MEDICATIONS?'])
    if medications is None:
        medications = _join_text(
            _extract_sentences(
                clinical_source,
                r'\b(?:medications?|meds?)\b',
            )
        )

    study_type = _join_text(
        sentence
        for sentence in _split_sentences(clinical_source)
        if re.search(r'\bEEG\b', sentence, flags=re.IGNORECASE)
        and re.search(r'\b(?:routine|portable|ambulatory|video|sleep|performed|recorded|electrodes?|study)\b', sentence, flags=re.IGNORECASE)
    )

    patient_history = _extract_section_by_headers(
        note_source,
        [
            r'CLINICAL HISTORY',
            r"HISTORY",
            r"PATIENT'?S CLINICAL HISTORY",
            r'HISTORY\s*/\s*REASON FOR MONITORING',
            r'REASON FOR STUDY',
            r'INDICATION(?: FOR EEG)?',
            r'CLINICAL INDICATION',
        ],
    )
    if patient_history is None:
        excluded = [study_type, medications]
        remaining = _without_exact_spans(clinical_source, excluded)
        patient_history = normalize_whitespace(remaining)

    return {
        'patient_history': patient_history,
        'study_type': study_type,
        'medications': medications,
    }


def _negated(text, keyword):
    if not text:
        return False
    return bool(
        re.search(
            rf'\b(?:no|not|without|absent|negative for|no definite|no evidence of)\b[^.]*\b{keyword}\b',
            text,
            flags=re.IGNORECASE,
        )
    )


def _positive_mention(text, keyword):
    if not text or not re.search(rf'\b{keyword}\b', text, flags=re.IGNORECASE):
        return False
    return not _negated(text, keyword)


def _extract_posterior_dominant_rhythm(background_text):
    if not background_text:
        return None
    match = re.search(
        r'\b(\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?)\s*Hz\b[^.]{0,80}\b(?:posterior|alpha|rhythm|PDR)\b'
        r'|\b(?:posterior|alpha|rhythm|PDR)\b[^.]{0,80}\b(\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?)\s*Hz\b',
        background_text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    value = match.group(1) or match.group(2)
    return re.sub(r'\s+', '', value).replace('–', '-')


def _extract_ekg_rhythm(ekg_text):
    if not ekg_text:
        return None
    match = re.search(
        r'\b(sinus rhythm)\b(?:\s+of)?\s+approximately\s+(\d+)\s+(?:beats per minute|bpm)\b',
        ekg_text,
        flags=re.IGNORECASE,
    )
    if match:
        return f'{match.group(1).lower()} approximately {match.group(2)} bpm'
    rhythm = re.search(r'\b(?:sinus rhythm|atrial fibrillation|paced rhythm|tachycardia|bradycardia)\b[^.]*', ekg_text, flags=re.IGNORECASE)
    return normalize_whitespace(rhythm.group(0)) if rhythm else normalize_whitespace(ekg_text)


def build_canonical_labels(canonical_sections):
    findings = canonical_sections.get('eeg_findings', {})
    impression = findings.get('impression_interpretation', {})
    impression_text = _join_text(impression.values())
    background_text = findings.get('background_activity')
    drowsiness_sleep = findings.get('drowsiness_sleep')
    activation = findings.get('activation_procedures', {})

    normal = bool(impression_text and re.search(r'\bwithin normal limits\b|\bnormal EEG\b|\bnormal study\b', impression_text, flags=re.IGNORECASE))
    abnormal = bool(impression_text and re.search(r'\babnormal (?:EEG|study|record)\b|\bis abnormal\b', impression_text, flags=re.IGNORECASE))
    if normal and not abnormal:
        abnormal = False

    if background_text and re.search(r'\bgood organization\b|\bgood reactiv', background_text, flags=re.IGNORECASE):
        background_label = 'normal organized waking background'
    else:
        background_label = normalize_whitespace(background_text)

    stage_ii_sleep_observed = None
    if drowsiness_sleep:
        if re.search(r'\bstage\s*(?:II|2)\s+sleep\b.*\b(?:not achieved|not seen|absent)\b', drowsiness_sleep, flags=re.IGNORECASE):
            stage_ii_sleep_observed = False
        elif re.search(r'\bstage\s*(?:II|2)\s+sleep\b', drowsiness_sleep, flags=re.IGNORECASE):
            stage_ii_sleep_observed = True

    return {
        'normal': normal,
        'abnormal': abnormal,
        'epileptiform': _positive_mention(impression_text, 'epileptiform'),
        'focal_abnormality': _positive_mention(impression_text, 'focal'),
        'seizure': _positive_mention(impression_text, 'seizure'),
        'background': background_label,
        'posterior_dominant_rhythm_hz': _extract_posterior_dominant_rhythm(background_text),
        'drowsiness_observed': bool(drowsiness_sleep and re.search(r'\bdrows\w*', drowsiness_sleep, flags=re.IGNORECASE)),
        'stage_ii_sleep_observed': stage_ii_sleep_observed,
        'hyperventilation_performed': bool(activation.get('hyperventilation') and not re.search(r'\bnot performed\b|\bnot done\b', activation.get('hyperventilation'), flags=re.IGNORECASE)),
        'photic_stimulation_performed': bool(activation.get('photic_stimulation') and not re.search(r'\bnot performed\b|\bnot done\b', activation.get('photic_stimulation'), flags=re.IGNORECASE)),
        'ekg_rhythm': _extract_ekg_rhythm(findings.get('ekg')),
    }


def build_canonical_report_sections(note_text, existing_extractions):
    """Build CELM-style canonical sections as deterministic post-processing after legacy LLM span extraction."""
    clinical_text = _all_legacy_section_text(
        existing_extractions,
        'patient_history_section_llm_extractions',
    )
    if not clinical_text:
        details_match = re.search(r'(?im)^\s*(?:DETAILS?|DESCRIPTION|EEG DESCRIPTION)\s*:', note_text)
        clinical_text = note_text[:details_match.start()].strip() if details_match else ''

    eeg_text = _all_legacy_section_text(existing_extractions, 'EEG_section_llm_extractions')
    if not eeg_text:
        eeg_text = _extract_section_by_headers(note_text, [r'DETAILS?', r'DESCRIPTION', r'EEG DESCRIPTION']) or ''

    reviewer_attestation = extract_reviewer_attestation(note_text) or extract_reviewer_attestation(eeg_text)
    eeg_text = _without_exact_spans(eeg_text, [reviewer_attestation])

    explicit_impression = _first_legacy_section_text(
        existing_extractions,
        'EEG_section_llm_extractions',
        ['impression:', 'interpretation:', 'impression/interpretation:'],
    )
    details_text, implicit_impression = split_impression_from_details(eeg_text)
    impression_text = normalize_whitespace(explicit_impression) or implicit_impression

    activation = extract_activation_procedures(details_text)
    ekg = extract_ekg(details_text)
    drowsiness_sleep = extract_drowsiness_sleep(details_text)
    background_activity = extract_background_activity(details_text)

    canonical_sections = {
        'clinical_context': extract_clinical_context(clinical_text, note_text),
        'eeg_findings': {
            'eeg_description_details': normalize_whitespace(details_text),
            'background_activity': background_activity,
            'drowsiness_sleep': drowsiness_sleep,
            'activation_procedures': activation,
            'ekg': ekg,
            'impression_interpretation': {
                'overall_result': _extract_overall_result(impression_text),
                'focal_abnormalities': _extract_impression_finding(impression_text, 'focal'),
                'epileptiform_abnormalities': _extract_impression_finding(impression_text, 'epileptiform'),
                'comparison': _extract_comparison(impression_text) or _extract_comparison(note_text),
            },
        },
        'reviewer_attestation': reviewer_attestation,
    }
    return canonical_sections


def run_canonical_normalization_example_test():
    example_report = """***** *****-year-old woman with history of dystonia presenting with episodes of dizziness. This is a routine EEG performed with anterior temporal as well as standard *****-***** electrodes. No relevant medications are listed.

DETAILS:
The record shows good organization at rest, consisting of predominantly 30-40 uV, 9-10 Hz posterior alpha activity with good reactivity. There is moderate beta activity bilaterally.

Brief drowsiness is characterized by decrease of eye blinks, attenuation of the background, and waxing and waning of the posterior alpha. Stage II sleep is not achieved.

Hyperventilation for 3 minutes produces mild bilateral buildup. Photic stimulation results in moderate driving bilaterally. EKG reveals an apparent sinus rhythm of approximately 75 beats per minute.

This EEG, performed during the waking and drowsy states, is within normal limits. There are no definite focal or epileptiform abnormalities. There are no prior EEGs available for comparison.

I, Dr. *****, have reviewed this study and agree with the resident's interpretation as documented."""
    existing_extractions = {
        'EEG_section_llm_extractions': {
            'EEG_sections': [
                {
                    'section_name': 'details:',
                    'section_text': example_report.split('DETAILS:', 1)[1].strip(),
                }
            ]
        },
        'patient_history_section_llm_extractions': {
            'CLINICAL_sections': [
                {
                    'section_name': 'history:',
                    'section_text': example_report.split('DETAILS:', 1)[0].strip(),
                }
            ]
        },
    }
    canonical_sections = build_canonical_report_sections(example_report, existing_extractions)
    canonical_labels = build_canonical_labels(canonical_sections)
    assert canonical_labels['normal'] is True
    assert canonical_labels['epileptiform'] is False
    assert canonical_labels['focal_abnormality'] is False
    assert canonical_labels['drowsiness_observed'] is True
    assert canonical_labels['stage_ii_sleep_observed'] is False
    assert canonical_sections['reviewer_attestation'] not in canonical_sections['eeg_findings']['eeg_description_details']
    return {
        'canonical_report_sections': canonical_sections,
        'canonical_labels': canonical_labels,
    }


parser = argparse.ArgumentParser()
parser.add_argument('--HEEDB_patients_path', type=str, default=None)
parser.add_argument('--site_id_filter', type=str, default=None)
parser.add_argument('--model_name', type=str, default="google/medgemma-4b-it")
parser.add_argument('--device', type=int, default=0)
parser.add_argument('--data_path', type=str, default=None)
parser.add_argument('--save_path', type=str, default=None)
parser.add_argument('--notes_path', type=str, default=None)
parser.add_argument('--report_txt_dir', type=str, default=None)
parser.add_argument('--allowed_reports_txt', type=str, default=None)
parser.add_argument('--num_repetitions', type=int, default=1)
parser.add_argument('--overwrite_existing_reports', type=bool, default=False)
parser.add_argument('--start_index', type=int, default=0)
parser.add_argument('--end_index', type=int, default=None)
parser.add_argument('--run_canonical_example_test', action='store_true')
args = parser.parse_args()

print(args)

if args.run_canonical_example_test:
    print(json.dumps(run_canonical_normalization_example_test(), indent=2))
    sys.exit(0)

import tqdm
import pandas as pd
from report_extract_utils import get_llm_response, extract_json, check_llm_extraction
from transformers import pipeline

pipe = pipeline("text-generation", model=args.model_name,device=args.device, max_new_tokens=4096)

data_path = args.data_path
save_path = args.save_path
notes_path = args.notes_path

if data_path is None and args.report_txt_dir is None:
    raise ValueError('data_path is required unless report_txt_dir is provided')
if save_path is None:
    raise ValueError('save_path is required')
if notes_path is None and args.report_txt_dir is None:
    raise ValueError('Either notes_path or report_txt_dir is required')

if '/' in args.model_name:
    save_model_name = args.model_name.split('/')[-1]
else:
    save_model_name = args.model_name

if args.site_id_filter is not None:
    save_path = os.path.join(save_path, args.site_id_filter)
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(os.path.join(save_path, f'{save_model_name}_llm_extracted_reports'), exist_ok=True)
    
    
########################################################
# Read neurology report metadata and filter for EEG related visits in the interested site
########################################################

# neurology_report_csv = pd.read_csv(os.path.join(data_path, 'I0001_Neurology_Reports_20thNovember.csv'))
# print('number of records in neurology reports: ', neurology_report_csv.shape[0])
# # get unique patient IDs
# unique_patient_ids_neurology_reports = neurology_report_csv['BDSPPatientID'].unique()
# print('number of unique patient IDs in neurology reports: ', len(unique_patient_ids_neurology_reports))

# if args.site_id_filter is not None:
#     print('Filtering for site_id: ', args.site_id_filter)
#     heedb_patients = pd.read_csv(f'{args.HEEDB_patients_path}/HEEDB_patients.csv') 
#     site_id_filter_patients = heedb_patients[heedb_patients['SiteID'] == args.site_id_filter]
#     print('number of patients in site_id: ', site_id_filter_patients.shape[0])
#     # filter patientes with matched EEG reports
#     site_id_filter_patients_with_matched_eeg_reports = site_id_filter_patients[site_id_filter_patients['MatchedEEGReports'] == 'Y']
#     print('number of patients with matched EEG reports: ', site_id_filter_patients_with_matched_eeg_reports.shape[0])
#     # filter neurology reports for site_id_filter_patients_with_matched_eeg_reports
#     neurology_report_csv= neurology_report_csv[neurology_report_csv['BDSPPatientID'].isin(site_id_filter_patients_with_matched_eeg_reports['BDSPPatientID'])]
#     print('number of records in neurology reports: after filtering for EEG related VisitTypeDSC and site_id_filter: ', neurology_report_csv.shape[0])
#     print('number of unique patient IDs in neurology reports: after filtering for EEG related VisitTypeDSC and site_id_filter: ', len(neurology_report_csv['BDSPPatientID'].unique()))

# # Filter neurology reports for EEG and ROUTINE EEG  visits
# neurology_report_csv_EEG = neurology_report_csv[neurology_report_csv['VisitTypeDSC'].isin(['EEG', 
#                                                                                            'ROUTINE EEG',
#                                                                                            'EEG SLEEP',
#                                                                                            'PORTABLE EEG',
#                                                                                            'COMPLEX EEG',
#                                                                                            'SLEEP EEG',
#                                                                                            '24H EEG',
#                                                                                            'EEG LONG TERM MONITORING',
#                                                                                            'AWAKE EEG',
#                                                                                            'EEG - SLEEP DEPRIVED',
#                                                                                            '48 HOUR AMBULATORY EEG WITH VIDEO',
#                                                                                            'EEG VISUAL EVOKE POTENTIAL',
#                                                                                            '24 HOUR VIDEO EEG',
#                                                                                            'EEG AUD EVOKE (BRAIN STEM)',
#                                                                                            '72 HOUR VIDEO EEG',
#                                                                                            'SLEEP/AWAKE EEG',
#                                                                                            '48 HOUR VIDEO EEG',
#                                                                                            '24 HOUR AMBULATORY EEG WITH VIDEO',
#                                                                                            '72 HOUR AMBULATORY EEG WITH VIDEO',
#                                                                                            '4 HOUR VIDEO EEG',
#                                                                                            'EXTENDED EEG',
#                                                                                            'EEG SENSORY EVOKE POT UPP',
#                                                                                            'EEG SENSORY EVOKE POT LWR',
#                                                                                            'EMU',
#                                                                                            ])]

# print('number of records in neurology reports: after filtering for EEG related VisitTypeDSC: ', neurology_report_csv_EEG.shape[0])
# # save visit type distribution
# visit_type_distribution = neurology_report_csv_EEG['VisitTypeDSC'].value_counts()
# print(visit_type_distribution)

# print('number of unique patient IDs in neurology reports: after filtering for EEG related VisitTypeDSC: ', len(neurology_report_csv_EEG['BDSPPatientID'].unique()))

# # save neurology_report_csv_EEG metadata
# neurology_report_csv_EEG.to_csv(os.path.join(save_path, f'neurology_report_metadata_EEG_{args.site_id_filter}.csv'), index=False)

if args.report_txt_dir is not None:
    report_files = sorted(glob.glob(os.path.join(args.report_txt_dir, "*.txt")))

    if args.allowed_reports_txt is not None:
        with open(args.allowed_reports_txt) as f:
            allowed_reports = {line.strip() for line in f if line.strip()}

        report_files = [
            path for path in report_files
            if os.path.basename(path) in allowed_reports
        ]

        print("allowed report names:", len(allowed_reports))
        print("matched report txt files found:", len(report_files))

    if len(report_files) == 0:
        raise ValueError(f"No .txt reports found in {args.report_txt_dir}")

    neurology_report_csv_EEG = pd.DataFrame([
        {
            "DeidentifiedName": os.path.basename(path),
            "Year": "",
            "VisitTypeDSC": "EEG",
            "ProcedureDSC": "EEG",
            "RecordType": "routine",
            "source_report_path": path,
        }
        for path in report_files
    ])

    print("number of report txt files:", len(neurology_report_csv_EEG))

else:
    neurology_report_csv = pd.read_csv(os.path.join(data_path, 'I0001_Neurology_Reports_20thNovember.csv'))
    print('number of records in neurology reports: ', neurology_report_csv.shape[0])

    unique_patient_ids_neurology_reports = neurology_report_csv['BDSPPatientID'].unique()
    print('number of unique patient IDs in neurology reports: ', len(unique_patient_ids_neurology_reports))

    if args.site_id_filter is not None:
        print('Filtering for site_id: ', args.site_id_filter)
        heedb_patients = pd.read_csv(f'{args.HEEDB_patients_path}/HEEDB_patients.csv')
        site_id_filter_patients = heedb_patients[heedb_patients['SiteID'] == args.site_id_filter]
        print('number of patients in site_id: ', site_id_filter_patients.shape[0])

        site_id_filter_patients_with_matched_eeg_reports = site_id_filter_patients[
            site_id_filter_patients['MatchedEEGReports'] == 'Y'
        ]
        print('number of patients with matched EEG reports: ', site_id_filter_patients_with_matched_eeg_reports.shape[0])

        neurology_report_csv = neurology_report_csv[
            neurology_report_csv['BDSPPatientID'].isin(
                site_id_filter_patients_with_matched_eeg_reports['BDSPPatientID']
            )
        ]

    neurology_report_csv_EEG = neurology_report_csv[
        neurology_report_csv['VisitTypeDSC'].isin([
            'EEG',
            'ROUTINE EEG',
            'EEG SLEEP',
            'PORTABLE EEG',
            'COMPLEX EEG',
            'SLEEP EEG',
            '24H EEG',
            'EEG LONG TERM MONITORING',
            'AWAKE EEG',
            'EEG - SLEEP DEPRIVED',
            '48 HOUR AMBULATORY EEG WITH VIDEO',
            'EEG VISUAL EVOKE POTENTIAL',
            '24 HOUR VIDEO EEG',
            'EEG AUD EVOKE (BRAIN STEM)',
            '72 HOUR VIDEO EEG',
            'SLEEP/AWAKE EEG',
            '48 HOUR VIDEO EEG',
            '24 HOUR AMBULATORY EEG WITH VIDEO',
            '72 HOUR AMBULATORY EEG WITH VIDEO',
            '4 HOUR VIDEO EEG',
            'EXTENDED EEG',
            'EEG SENSORY EVOKE POT UPP',
            'EEG SENSORY EVOKE POT LWR',
            'EMU',
        ])
    ]

print('number of records in neurology reports after EEG filtering:', neurology_report_csv_EEG.shape[0])

neurology_report_csv_EEG.to_csv(
    os.path.join(save_path, f'neurology_report_metadata_EEG_{args.site_id_filter}.csv'),
    index=False
)
  
########################################################
# Prompt for EEG sections extraction
########################################################

task_prompt_EEG = """You are a precise text extraction system. Your ONLY job is to locate and copy text exactly.

**Task:** Extract the [SECTION_NAME] section from the neurology report below.

**Rules (STRICTLY ENFORCED):**
1. Find the line starting with "{section_name}:" (case-insensitive)
2. Extract ALL text from after the colon until the next section header or end of document
3. Section headers are uppercase words followed by a colon (e.g., "INDICATION:", "METHOD:", "DETAIL:")
4. Copy the text CHARACTER-FOR-CHARACTER - no paraphrasing, no corrections, no modifications
5. Preserve all original formatting, typos, asterisks, timestamps, and line breaks
6. If "{section_name}:" does not exist in the report, return exactly: None

**Output:** Return ONLY this JSON structure, with no preamble, explanation, or markdown:
```json
{"section_text": "complete unmodified text of that section"}
```

Now process the following neurology report for [SECTION_NAME] section:

**REPORT TO PROCESS:**

[REPORT_TEXT]
"""


########################################################
# Extract and format neurology reports
########################################################
failed_eeg_sections_notes=[]
failed_clinical_sections_notes=[]

sections_dict = {

    'EEG_sections': [ 'details:', 'detail:','epileptiform abnormalities:',"sleep:","background:","eeg classification:","summary of the findings:",
                        "clinical significance:","eeg artifacts:","marked events and other clinical events:" ,"impression:",
                        "interictal epileptiform abnormalities:", "events/seizures:", "seizures:", 
                        "description:", "electroencephalogram description:", "eeg description:", "interpretation:",
                        "impression/interpretation:", "impression and interpretation:",
                        "background activity:", "other activity:", 
                        ],
    
    
    'Clincal_sections': ['history:', 'clinical history:', "patient's clinical history:", "history/reason for monitoring:",
                            'indication:', 'comparison:', "indication for eeg:",
                            "clinical indication:", "reason for study:", "medications:", "current medications:"
                            ],

}
for i in tqdm.tqdm(range(neurology_report_csv_EEG.shape[0])):
    if i < args.start_index:
        continue
    if args.end_index is not None and i > args.end_index:
        break

    note_file_name = neurology_report_csv_EEG['DeidentifiedName'].iloc[i]
    year = neurology_report_csv_EEG['Year'].iloc[i]
    VisitTypeDSC = neurology_report_csv_EEG['VisitTypeDSC'].iloc[i]

    if args.report_txt_dir is not None:
        note_file_path = neurology_report_csv_EEG['source_report_path'].iloc[i]
    else:
        note_file_path = os.path.join(notes_path, str(year), note_file_name)

    save_note_file_name = note_file_name.replace('.txt', '.json')
    save_note_path = os.path.join(
        save_path,
        f'{save_model_name}_llm_extracted_reports',
        save_note_file_name
    )

    if os.path.exists(save_note_path) and not args.overwrite_existing_reports:
        continue

    with open(note_file_path, 'r') as f:
        note_text = f.read()
    
    
    note_text_for_detection = note_text.lower()
    
    processed_report_dict = {'VisitTypeDSC': VisitTypeDSC,
                             'DeidentifiedName': note_file_name,
                             'Year': str(year),
                             'note_text': note_text}
    # try:
    eeg_sections = []
    existing_eeg_sections = []
    for section_name in sections_dict['EEG_sections']:
        if section_name in note_text_for_detection:
            existing_eeg_sections.append(section_name)
        else:
            continue
        task_prompt_EEG_edited = task_prompt_EEG.replace('[SECTION_NAME]', section_name)
        task_prompt_EEG_edited = task_prompt_EEG_edited.replace('{section_name}', section_name)
        task_prompt_EEG_edited = task_prompt_EEG_edited.replace('[REPORT_TEXT]', note_text)
        extract_eeg_sections_response = get_llm_response(pipe, task_prompt_EEG_edited)
        try:
            extract_eeg_sections_response_json = extract_json(extract_eeg_sections_response)
            temp_dict = {'section_name': section_name, 'section_text': extract_eeg_sections_response_json['section_text']}
            eeg_sections.append(temp_dict)
        except Exception as e:
            continue
    
    if len(eeg_sections) == 0:
        failed_eeg_sections_notes.append(note_file_name)

    processed_report_dict['EEG_section_llm_extractions'] = {"EEG_sections": eeg_sections}
    
    clinical_sections = []
    existing_clinical_sections = []
    for section_name in sections_dict['Clincal_sections']:
        if section_name in note_text_for_detection:
            existing_clinical_sections.append(section_name)
        else:
            continue
        task_prompt_EEG_edited = task_prompt_EEG.replace('[SECTION_NAME]', section_name)
        task_prompt_EEG_edited = task_prompt_EEG_edited.replace('{section_name}', section_name)
        task_prompt_EEG_edited = task_prompt_EEG_edited.replace('[REPORT_TEXT]', note_text)
        extract_eeg_sections_response = get_llm_response(pipe, task_prompt_EEG_edited)
        try:
            extract_eeg_sections_response_json = extract_json(extract_eeg_sections_response)
            temp_dict = {'section_name': section_name, 'section_text': extract_eeg_sections_response_json['section_text']}
            clinical_sections.append(temp_dict)
        except Exception as e:
            continue
    
    if len(clinical_sections) == 0:
        details_pos = note_text_for_detection.find("details:")
        detail_pos = note_text_for_detection.find("detail:")

        starts = [p for p in [details_pos, detail_pos] if p != -1]

        if len(starts) > 0:
            clinical_text = note_text[:min(starts)].strip()

            if clinical_text:
                clinical_sections.append({
                    "section_name": "history:",
                    "section_text": clinical_text
                })
                existing_clinical_sections.append("history:")

    if len(clinical_sections) == 0:
        failed_clinical_sections_notes.append(note_file_name)

    processed_report_dict['extracted_eeg_section_names'] = existing_eeg_sections
    processed_report_dict['extracted_clinical_section_names'] = existing_clinical_sections
    processed_report_dict['patient_history_section_llm_extractions'] = {"CLINICAL_sections": clinical_sections}

    canonical_report_sections = build_canonical_report_sections(note_text, processed_report_dict)
    processed_report_dict['canonical_report_sections'] = canonical_report_sections
    processed_report_dict['canonical_labels'] = build_canonical_labels(canonical_report_sections)
    
    
    # Get extraction scores
    scores = {}
    if len(eeg_sections) > 0:
        scores['eeg_sections'] = check_llm_extraction(note_text, processed_report_dict['EEG_section_llm_extractions']['EEG_sections'], use_similarity=True)
    if len(clinical_sections) > 0:
        scores['clinical_sections'] = check_llm_extraction(note_text, processed_report_dict['patient_history_section_llm_extractions']['CLINICAL_sections'], use_similarity=True)
    processed_report_dict['extraction_scores'] = scores

    # save processed report
    with open(os.path.join(save_path, f'{save_model_name}_llm_extracted_reports', f'{save_note_file_name}'), 'w') as f:
        json.dump(processed_report_dict, f)
    
    
    
    # intermediate saves of failed
    if i%10==0:
        with open(os.path.join(save_path, f'{save_model_name}_failed_eeg_notes_{args.start_index}_{args.end_index}.txt'), 'w') as f:
            for note in failed_eeg_sections_notes:
                f.write(note + '\n')
        with open(os.path.join(save_path, f'{save_model_name}_failed_clinical_notes_{args.start_index}_{args.end_index}.txt'), 'w') as f:
            for note in failed_clinical_sections_notes:
                f.write(note + '\n')
        


# save failed notes
with open(os.path.join(save_path, f'{save_model_name}_failed_eeg_notes_{args.start_index}_{args.end_index}.txt'), 'w') as f:
    for note in failed_eeg_sections_notes:
        f.write(note + '\n')
with open(os.path.join(save_path, f'{save_model_name}_failed_clinical_notes_{args.start_index}_{args.end_index}.txt'), 'w') as f:
    for note in failed_clinical_sections_notes:
        f.write(note + '\n')

    
    
    
            
            
