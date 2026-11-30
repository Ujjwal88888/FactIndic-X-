import sys
sys.path.insert(0, 'backend')
import re
from app.datasets.sample_benchmarks import BENCHMARK_DATASET
from app.retrieval.passage_chunker import chunk_document_into_passages
from app.retrieval.hybrid_retriever import retriever
from app.claim_extraction.extractor import extract_claims
from app.ingestion.text_cleaner import devanagari_to_arabic_numerals

INDIC_QUANTITY_UNITS = (
    r"crore|lakh|million|billion|trillion|"
    r"करोड़|लाख|"
    r"কোটি|লাখ|লক্ষ|"
    r"கோடி|லட்சம்|"
    r"కోట్లు|లక్షలు|"
    r"mw|मेगावाट|মেগাওয়াট|மெகாவாட்|మెగావాట్లు"
)

def extract_improved_numbers(text: str):
    norm = devanagari_to_arabic_numerals(text.lower())
    q_matches = list(re.finditer(rf"(?:₹|\$|rs\.?|inr)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*({INDIC_QUANTITY_UNITS})", norm))
    quantities = []
    used_spans = []
    for m in q_matches:
        num_clean = m.group(1).replace(',', '')
        unit = m.group(2)
        raw_val = f"{num_clean} {unit}"
        quantities.append({'raw': raw_val, 'orig': m.group(0).strip(), 'num': num_clean, 'unit': unit, 'type': 'quantity'})
        used_spans.append(m.span())
        
    years = []
    for m in re.finditer(r"\b(19\d{2}|20\d{2})\b", norm):
        if not any(s <= m.start() and m.end() <= e for s, e in used_spans):
            years.append({'raw': m.group(1), 'orig': m.group(1), 'num': m.group(1), 'type': 'year'})
            used_spans.append(m.span())
            
    pcts = []
    for m in re.finditer(r"(\d+(?:,\d+)*(?:\.\d+)?)\s*(?:%|percent|प्रतिशत|শতাংশ|ভাগ|சதவீதம்|శాతం)", norm):
        num_clean = m.group(1).replace(',', '')
        pcts.append({'raw': f"{num_clean}%", 'orig': m.group(0).strip(), 'num': num_clean, 'type': 'percentage'})
        used_spans.append(m.span())
        
    standalones = []
    for m in re.finditer(r"\b(\d+(?:,\d+)*(?:\.\d+)?)\b", norm):
        if not any(s <= m.start() and m.end() <= e for s, e in used_spans):
            num_clean = m.group(1).replace(',', '')
            standalones.append({'raw': num_clean, 'orig': m.group(0).strip(), 'num': num_clean, 'type': 'number'})
            
    return quantities + years + pcts + standalones

def correct_num_test(claim: str, evidence: str):
    claim_nums = extract_improved_numbers(claim)
    ev_nums = extract_improved_numbers(evidence)
    corrected = claim
    c_quantities = [n for n in claim_nums if n['type'] in ('quantity', 'percentage')]
    e_quantities = [n for n in ev_nums if n['type'] in ('quantity', 'percentage')]
    
    for cq in c_quantities:
        if any(eq['raw'] == cq['raw'] or (eq['num'] == cq['num'] and eq.get('unit') == cq.get('unit')) for eq in e_quantities):
            continue
        match_eq = None
        for eq in e_quantities:
            if eq.get('unit') == cq.get('unit'):
                match_eq = eq
                break
        if not match_eq and e_quantities:
            match_eq = e_quantities[0]
            
        if match_eq:
            unit_pat = re.escape(cq.get('unit', ''))
            num_pat = re.escape(cq['num'])
            pattern = rf"(?:₹|\$|rs\.?|inr)?\s*(?:{num_pat}|[\d,]+)\s*{unit_pat}"
            # Check if original had currency prefix
            has_rupee = "₹" in claim
            prefix = "₹" if has_rupee else ""
            corrected = re.sub(pattern, f"{prefix}{match_eq['num']} {match_eq['unit']}", corrected, count=1, flags=re.IGNORECASE)
            
    return corrected

for s in BENCHMARK_DATASET:
    source_text = s['source_text']
    candidate = s['candidate_summary']
    passages = chunk_document_into_passages(source_text)
    retriever.index_passages(passages)
    claims = extract_claims(candidate)
    ev_matches = retriever.retrieve_for_all_claims(claims, top_k=4)
    ev_dict = {m.claim_id: m.retrieved_passages for m in ev_matches}
    
    print(f"\n=== {s['id']} ({s['language'].value}) ===")
    for c in claims:
        all_ev = " ".join([p.text for p in ev_dict[c.claim_id]])
        corr = correct_num_test(c.text, all_ev)
        print(f"Claim: {c.text}")
        print(f"NumCorr: {corr}")
