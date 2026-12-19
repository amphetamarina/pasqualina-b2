"""British vs. American English dialect marker detection and AmE-compatible slicing.

Policy: Valid British English is out of scope (not treated as an error).
- Training splits filter out sentences matching BrE-only markers so the model
  does not learn British conventions.
- Evaluation reports both full benchmark scores and the AmE-compatible slice
  (sentences free of BrE-only markers).
"""

import re

BRE_WORD_PATTERN = re.compile(
    r"\b("
    r"colour\w*|favour\w*|behaviour\w*|honour\w*|labour\w*|neighbour\w*|humour\w*|flavour\w*|rumour\w*|"
    r"centre\w*|theatre\w*|metre\w*|litre\w*|fibre\w*|"
    r"analyse\w*|realise\w*|organise\w*|recognise\w*|apologise\w*|criticise\w*|emphasise\w*|specialise\w*|prioritise\w*|minimise\w*|maximise\w*|optimise\w*|standardise\w*|summarise\w*|"
    r"programme\w*|travell(?:ed|ing|er|ers)|cancell(?:ed|ing)|modell(?:ed|ing)|labell(?:ed|ing)|fulfil(?:s|ment)?|"
    r"whilst|catalogue\w*|dialogue\w*|defence|offence|licence|cheque\w*|kerb\w*|grey\w*|cosy|practise\w*|"
    r"learnt|spelt|dreamt|burnt|smelt|spoilt|"
    r"maths|mum|mums|flatmate\w*|rubbish|lorry|lorries|petrol|biscuit\w*|queueing|aeroplane\w*|pyjama\w*|tyre\w*|aluminium|"
    r"enrol(?:s|ment)?|skilful|wilful|instalment\w*|judgement\w*|acknowledgement\w*"
    r")\b",
    flags=re.IGNORECASE,
)

BRE_PHRASE_PATTERN = re.compile(
    r"\b("
    r"at the weekend|at weekends|in hospital|at university|different to|on holiday|mobile phone|mobile phones|have a look|take a decision"
    r")\b",
    flags=re.IGNORECASE,
)

# Note: "take a decision" is ALSO a Portuguese calque ("tomar uma decisão"), so we separate
# strict BrE-spelling/lexical markers from calque-overlapping phrases when filtering calques.
BRE_STRICT_PHRASE_PATTERN = re.compile(
    r"\b("
    r"at the weekend|at weekends|in hospital|at university|different to|on holiday|mobile phone|mobile phones"
    r")\b",
    flags=re.IGNORECASE,
)

AME_WORD_PATTERN = re.compile(
    r"\b("
    r"color\w*|favor\w*|behavior\w*|honor\w*|labor\w*|neighbor\w*|humor\w*|flavor\w*|rumor\w*|"
    r"center\w*|theater\w*|meter\w*|liter\w*|fiber\w*|"
    r"analyze\w*|realize\w*|organize\w*|recognize\w*|apologize\w*|criticize\w*|emphasize\w*|specialize\w*|prioritize\w*|minimize\w*|maximize\w*|optimize\w*|standardize\w*|summarize\w*|"
    r"travel(?:ed|ing|er|ers)|cancel(?:ed|ing)|defense|offense|checkbook|curb|gray|cozy|math|mom|moms|cell\s?phone|apartment|truck|gasoline|airplane|pajama\w*|tire\w*|aluminum"
    r")\b",
    flags=re.IGNORECASE,
)


def has_bre_marker(text: str) -> bool:
    """Return True if text contains a British-English-only lexical/phrase marker."""
    return bool(BRE_WORD_PATTERN.search(text) or BRE_STRICT_PHRASE_PATTERN.search(text))


def has_ame_marker(text: str) -> bool:
    """Return True if text contains an American-English lexical marker."""
    return bool(AME_WORD_PATTERN.search(text))
