from __future__ import annotations

def evaluate_predictions(expected_rows, predicted_rows):
    has_evidence = bool(predicted_rows) and all('candidate_codes' in r for r in predicted_rows)
    if has_evidence and (len(predicted_rows) != len(expected_rows) or any(
        e.get('description') != p.get('description') for e, p in zip(expected_rows, predicted_rows)
    )):
        raise ValueError('Pilot comparison requires the same descriptions in the same row order as the answer key.')
    total=min(len(expected_rows), len(predicted_rows)); wrong=[]; ok=0
    for i in range(total):
        exp=str(expected_rows[i].get('code') or expected_rows[i].get('expected_code') or '').strip()
        got=str(predicted_rows[i].get('suggested_code') or predicted_rows[i].get('code') or '').strip()
        if exp == got and exp: ok += 1
        else: wrong.append({"row":i+1,"description":expected_rows[i].get('description',''),"expected_code":exp,"suggested_code":got})
    if len(expected_rows)>total:
        for i in range(total,len(expected_rows)):
            wrong.append({"row":i+1,"description":expected_rows[i].get('description',''),"expected_code":expected_rows[i].get('code',''),"suggested_code":""})
    total=max(len(expected_rows), len(predicted_rows), total)
    report = {"total":total,"correct":ok,"wrong":len(wrong),"accuracy": (ok/total if total else 0.0), "wrong_rows":wrong}
    report['blank_predictions'] = sum(not (r.get('suggested_code') or r.get('code')) for r in predicted_rows)
    if has_evidence:
        report['shortlist_hits'] = sum(e.get('code') in p['candidate_codes'] for e, p in zip(expected_rows, predicted_rows))
        report['shortlist_total'] = len(expected_rows)
    return report
