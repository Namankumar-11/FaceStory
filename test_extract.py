from facedna_extractor import extract_facedna
import json

result = extract_facedna("she has a slim face, round nose tip, black hair, ponytail, and big forehead")
print(json.dumps(result, indent=2))