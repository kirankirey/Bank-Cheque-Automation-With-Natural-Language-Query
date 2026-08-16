# extractor.py
import re
from dateutil import parser as date_parser
import spacy

nlp = spacy.load("en_core_web_sm")
# Common OCR misreads in numeric contexts
NUMERIC_FIXES = {
    'O': '0', 'o': '0',
    'l': '1', 'I': '1',
    'S': '5', 's': '5',
    'B': '8',
}

# Word-numbers used in "amount in words" on cheques
WORD_NUMBERS = {
    'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14,
    'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18,
    'nineteen': 19, 'twenty': 20, 'thirty': 30, 'forty': 40,
    'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
    'hundred': 100, 'thousand': 1000, 'lakh': 100000, 'million': 1000000,
}

DATE_PATTERN = re.compile(r'\b\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}\b')
NUMERIC_AMOUNT_PATTERN = re.compile(r'\b[\d][\d,OolISBso]*\.?\d{0,2}\b')


def clean_numeric_string(s):
    """Fix common OCR letter/digit confusions inside a numeric-looking string."""
    return ''.join(NUMERIC_FIXES.get(ch, ch) for ch in s)


def words_to_number(text):
    """Very simplified word-to-number parser for cheque amount-in-words."""
    tokens = re.findall(r'[a-zA-Z]+', text.lower())
    total = 0
    current = 0
    for word in tokens:
        if word in WORD_NUMBERS:
            value = WORD_NUMBERS[word]
            if value == 100:
                current = max(current, 1) * value
            elif value >= 1000:
                current = max(current, 1) * value
                total += current
                current = 0
            else:
                current += value
    return total + current if (total + current) > 0 else None


def find_date(chunks):
    for chunk in chunks:
        match = DATE_PATTERN.search(chunk['text'])
        if match:
            try:
                parsed = date_parser.parse(match.group(), dayfirst=True, fuzzy=True)
                return parsed.date().isoformat()
            except (ValueError, OverflowError):
                continue
    return None


def find_amount_near_anchor(chunks, anchor_keywords=('sum of', 'amount', 'rs.', 'npr')):
    """Find the numeric amount by anchoring to a known cheque phrase,
    then looking at nearby chunks on the same line, instead of trusting magnitude alone."""
    anchor_chunk = None
    for chunk in chunks:
        if any(k in chunk['text'].lower() for k in anchor_keywords):
            anchor_chunk = chunk
            break

    if anchor_chunk is None:
        return None

    anchor_y = (anchor_chunk['bbox'][0][1] + anchor_chunk['bbox'][2][1]) / 2
    y_tolerance = 25  # wider than payee's, handwriting boxes vary more in height

    candidates = []
    for chunk in chunks:
        if chunk is anchor_chunk:
            continue
        chunk_y = (chunk['bbox'][0][1] + chunk['bbox'][2][1]) / 2
        if abs(chunk_y - anchor_y) < y_tolerance:
            cleaned = clean_numeric_string(chunk['text'])
            digits_only = re.sub(r'[^\d]', '', cleaned)
            if digits_only and 1 <= len(digits_only) <= 7:  # cheque amounts are realistically under 8 digits
                candidates.append((chunk['bbox'][0][0], float(digits_only)))

    if not candidates:
        return None

    # amount box is typically the rightmost numeric chunk on that line
    candidates.sort(key=lambda c: c[0])
    return candidates[-1][1]
    


def find_word_amount(chunks):
    best = None
    for chunk in chunks:
        if any(w in chunk['text'].lower() for w in ['thousand', 'hundred', 'lakh', 'only']):
            value = words_to_number(chunk['text'])
            if value:
                best = value
    return best

def find_numeric_amount(chunks, max_digits=7):
    candidates = []
    for chunk in chunks:
        cleaned = clean_numeric_string(chunk['text'])
        digits_only = re.sub(r'[^\d]', '', cleaned)
        if digits_only and 1 <= len(digits_only) <= max_digits:
            candidates.append(float(digits_only))
    return max(candidates) if candidates else None


def find_payee_ner(chunks):
    """
    Find payee using NER, anchored to text near 'Pay' to avoid
    picking up the bank's name (also an ORG/PERSON-shaped entity).
    """
    raw_text = ' '.join(c['text'] for c in chunks)

    pay_idx = raw_text.lower().find('pay')
    if pay_idx == -1:
        return None

    window = raw_text[pay_idx: pay_idx + 60]
    doc = nlp(window)

    for ent in doc.ents:
        if ent.label_ in ('PERSON', 'ORG'):
            return ent.text.strip()

    return None


def extract_fields(chunks):
    raw_text = ' '.join(c['text'] for c in chunks)

    numeric_amount = find_amount_near_anchor(chunks)
    if numeric_amount is None:
        numeric_amount = find_numeric_amount(chunks)  # fallback to old method

    word_amount = find_word_amount(chunks)
    payee = find_payee_ner(chunks)
    if payee is None:
        payee = find_payee(chunks)  # fallback to position-based method

    amount_mismatch = (
        numeric_amount is not None and word_amount is not None
        and abs(numeric_amount - word_amount) > 0.01
    )

    return {
        'date': find_date(chunks),
        'numeric_amount': numeric_amount,
        'word_amount': word_amount,
        'amount_mismatch': amount_mismatch,
        'final_amount': numeric_amount or word_amount,
        'payee': payee,
        'raw_text': raw_text,
    }
    
def find_payee(chunks):
    """Find text near "Pay" on the asame horizontal line"""
    pay_chunk = None
    for chunk in chunks:
        text_lower = chunk['text'].lower()
        if 'pay' in text_lower and len(text_lower)<30: # avoid matching payee style
            pay_chunk = chunk
            break
    
    if pay_chunk is None:
        return None
    
    # bbox is 4 points so
    pay_y = (pay_chunk['bbox'][0][1]+ pay_chunk['bbox'][2][1])/2 # vertical center
    pay_x_right = pay_chunk['bbox'][1][0]
    
    
    same_line_candidates = []

    for chunk in chunks:
        if chunk is pay_chunk:
            continue
        chunk_y = (chunk['bbox'][0][1] + chunk['bbox'][2][1]) / 2
        chunk_x_left = chunk['bbox'][0][0] 
        
        y_tolerance = 15  # pixels — tune based on your image resolution
        if abs(chunk_y - pay_y) < y_tolerance and chunk_x_left > pay_x_right:
            same_line_candidates.append(chunk)
            
        if not same_line_candidates:
            return None

    # Sort left-to-right (reading order) and join
    same_line_candidates.sort(key=lambda c: c['bbox'][0][0])
    payee_name = ' '.join(c['text'] for c in same_line_candidates)
    return payee_name.strip()