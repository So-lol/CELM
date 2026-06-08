import os, glob, json

files = glob.glob(os.environ["CELM_FULL_ROOT"] + "/S0002/*_llm_extracted_reports/*.json")
print("json count:", len(files))
print("example:", files[0])

with open(files[0]) as f:
    x = json.load(f)

print("report:", x["DeidentifiedName"])
print("eeg section names:", x["extracted_eeg_section_names"])
for s in x["EEG_section_llm_extractions"]["EEG_sections"]:
    print("\nSECTION:", s["section_name"])
    print(repr(s["section_text"][:800]))