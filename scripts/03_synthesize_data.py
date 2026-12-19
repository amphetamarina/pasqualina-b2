#!/usr/bin/env python3
"""Colab GPU script: Pattern-verified batched vLLM synthetic dataset & preference triplet generator.

Generates four high-precision streams in one vLLM session:
  1. Pattern-verified Forward PT-EN Calque Triplets (18 categories x 80+ concrete PT->EN error patterns
     x 3 registers x 54 topics) with programmatic verification that the target calque appears in x
     and is surgically repaired in y_chosen (zero spurious synonym swaps!).
  2. Backward LLM PT-EN calque corruptions on real human-written AmE seeds (scoped to broadly
     applicable grammatical/calque categories so y_chosen is 100% real human AmE).
  3. Over-edited meaning-preserving HARD negatives (y_rejected) across 3 length bands
     (50% moderately verbose/corporate 1.2x-1.6x, 35% same-length stiff paraphrase,
     15% slightly compressed rewrite) for Clean Native AmE identity pairs, Backward calques,
     and W&I/FCE GEC pairs.
"""

import argparse
import json
import pathlib
import random
import re
import time

from vllm import LLM, SamplingParams

# Concrete, authentic Brazilian Portuguese -> English calque patterns:
# Each entry is (wrong_phrase_regex, wrong_display, minimal_fix_display, hint)
CALQUE_PATTERNS: dict[str, list[tuple[str, str, str, str]]] = {
    "false_friends_people_places": [
        (r"\bparents\b", "parents", "relatives", "PT 'parentes' = extended family/relatives (e.g., cousins, aunts, uncles)"),
        (r"\blibrary\b", "library", "bookstore", "PT 'livraria' = bookstore where you buy books (not borrow)"),
        (r"\bcollege\b", "college", "department", "PT 'faculdade' used for a university department or school"),
        (r"\bstranger\b", "stranger", "foreigner", "PT 'estrangeiro' = foreigner (someone from another country)"),
        (r"\blunch\b", "lunch", "snack", "PT 'lanche' = afternoon snack (not midday lunch)"),
        (r"\bnovel\b", "novel", "soap opera", "PT 'novela' = TV soap opera (not a printed book)"),
    ],
    "false_friends_adjectives": [
        (r"\bactually\b", "actually", "currently", "PT 'atualmente' = currently (time, e.g., 'Actually I live in Austin')"),
        (r"\bactual\b", "actual", "current", "PT 'atual' = current (e.g., 'our actual manager/version')"),
        (r"\bsensible\b", "sensible", "sensitive", "PT 'sensível' = sensitive (delicate topic, PII data, skin)"),
        (r"\bsympathetic\b", "sympathetic", "friendly", "PT 'simpático' = friendly/nice person"),
        (r"\bparticular\b", "particular", "private", "PT 'particular' = private (school, clinic, meeting, car)"),
        (r"\bcompromised\b", "compromised", "committed", "PT 'comprometido' = dedicated/committed to a team or project"),
        (r"\beducated\b", "educated", "polite", "PT 'educado' = polite/well-mannered (not formally schooled)"),
    ],
    "false_friends_verbs": [
        (r"\bpretend(?:s|ed|ing)?\b", "pretend", "intend / plan", "PT 'pretender' = intend/plan to do something"),
        (r"\brealiz(?:e|ed|es|ing)\b", "realize", "carry out / run", "PT 'realizar' = carry out/conduct/run a test, survey, or meeting"),
        (r"\bpush(?:ed|es|ing)?\b", "push", "pull", "PT 'puxar' = pull (a door, rope, cable, or Git branch)"),
        (r"\battend(?:ed|s|ing)?\b", "attend", "serve / help", "PT 'atender' = serve/help a customer or answer a phone call"),
        (r"\bsupport(?:ed|s|ing)?\b", "support", "stand / tolerate", "PT 'suportar' = tolerate/stand noise, heat, or stress"),
        (r"\bresum(?:e|ed|es|ing)\b", "resume", "summarize", "PT 'resumir' = summarize a document, call, or report"),
        (r"\bassist(?:ed|s|ing)? the (?:game|movie|match|video|webinar|talk|presentation)\b", "assist the webinar", "watch / attend the webinar", "PT 'assistir' = watch/attend"),
    ],
    "tech_domain_calques": [
        (r"\bfell\b", "fell", "went down", "PT 'o servidor caiu' -> 'the server went down'"),
        (r"\bin the area\b", "in the area", "in this field", "PT 'na área' -> 'in this field' (e.g. 10 years of experience in this field)"),
        (r"\bmake (?:the |a )?deploy(?: of)?\b", "make the deploy of", "deploy", "PT 'fazer o deploy de' -> 'deploy <service/release>' (ensure direct object!)"),
        (r"\bmake (?:the |a )?upload of\b", "make the upload of", "upload", "PT 'fazer o upload de' -> 'upload <file/logs>' (ensure direct object, NO 'for'!)"),
        (r"\bmake (?:the |a )?login\b", "make login", "log in", "PT 'fazer login' -> 'log in'"),
        (r"\braise the (?:server|service|code|environment)\b", "raise the service", "spin up / bring up the service", "PT 'subir o serviço' -> 'bring up / spin up the service'"),
        (r"\bpassed through\b", "passed through", "went through / experienced", "PT 'passou por' -> 'experienced / went through an outage/review'"),
        (r"\bin production environment\b", "in production environment", "in production", "PT 'em ambiente de produção' -> 'in production'"),
    ],
    "light_verb_collocations": [
        (r"\bmak(?:e|es|ing) a question\b|\bmade a question\b", "make a question", "ask a question", "PT 'fazer uma pergunta' -> 'ask a question' (match tense!)"),
        (r"\bgiv(?:e|es|ing) a look\b|\bgave a look\b", "give a look", "take a look", "PT 'dar uma olhada' -> 'take a look' (past: gave -> took!)"),
        (r"\btak(?:e|es|ing) a decision\b|\btook a decision\b", "take a decision", "make a decision", "PT 'tomar uma decisão' -> 'make a decision' (past: took -> made!)"),
        (r"\bdo(?:es|ing)? a party\b|\bdid a party\b", "do a party", "throw a party", "PT 'fazer uma festa' -> 'throw a party' (past: did -> threw!)"),
        (r"\bdo(?:es|ing)? a mistake\b|\bdid a mistake\b", "do a mistake", "make a mistake", "PT 'fazer um erro' -> 'make a mistake' (past: did -> made!)"),
        (r"\bhave sure\b|\bhas sure\b", "have sure", "be sure", "PT 'ter certeza' -> 'be sure' (e.g. 'I am sure')"),
        (r"\btake a doubt\b|\bclear a doubt\b", "take a doubt", "ask a question", "PT 'tirar uma dúvida' -> 'ask/answer a question'"),
        (r"\bmake a travel\b|\bmade a travel\b", "make a travel", "take a trip", "PT 'fazer uma viagem' -> 'take a trip' (past: made -> took!)"),
    ],
    "prepositions": [
        (r"\bdepends? of\b", "depends of", "depends on", "PT 'depende de' -> 'depends on'"),
        (r"\bin the weekend\b", "in the weekend", "on the weekend", "PT 'no fim de semana' -> 'on the weekend'"),
        (r"\bexplain me\b", "explain me", "explain to me", "PT 'me explica' -> 'explain to me'"),
        (r"\bparticipat(?:e|ed|es|ing) of\b", "participate of", "participate in", "PT 'participar de' -> 'participate in'"),
        (r"\binterested on\b", "interested on", "interested in", "PT 'interessado em' -> 'interested in'"),
        (r"\bgood in\b", "good in", "good at", "PT 'bom em' -> 'good at'"),
        (r"\bconsists? in\b", "consists in", "consists of", "PT 'consiste em' -> 'consists of'"),
        (r"\bbased in\b", "based in", "based on", "PT 'baseado em' -> 'based on' (ONLY when referring to data/evidence/metrics, never geographic location!)"),
    ],
    "prepositional_verbs_gerunds": [
        (r"\bthink(?:ing|s)? in\b", "thinking in", "thinking about / of", "PT 'pensando em' -> 'thinking of/about'"),
        (r"\bdream(?:ing|s|ed)? with\b", "dream with", "dream of / about", "PT 'sonhar com' -> 'dream of/about'"),
        (r"\bfocused in\b", "focused in", "focused on", "PT 'focado em' -> 'focused on'"),
        (r"\binstead to\b", "instead to", "instead of + -ing", "PT 'em vez de' -> 'instead of + gerund'"),
        (r"\bresponsible to [a-z]+\b", "responsible to <verb>", "responsible for <verb>-ing", "PT 'responsável por' -> 'responsible for -ing'"),
        (r"\blook(?:ing)? forward to (?:see|meet|hear|work|talk)\b", "looking forward to meet", "looking forward to meeting", "gerund after 'look forward to'"),
    ],
    "tense_duration_present_perfect": [
        (r"\b(?:work|works|live|lives|use|uses|know|knows|wait|waits|study|studies) .{1,35}\bsince\b", "present simple + since", "present perfect + since", "PT 'trabalho aqui desde 2021' -> 'I have worked here since 2021'"),
        (r"\b(?:work|works|live|lives|use|uses|run|runs|maintain|maintains) .{1,35}\bfor \d+ (?:years|months|weeks|days)\b", "present simple + for N years", "present perfect + for N years", "PT 'usamos isso há 3 anos' -> 'We have used this for 3 years'"),
        (r"\b(?:am|is|are) here since\b", "am here since", "have been here since", "PT 'estou aqui desde' -> 'have been here since'"),
        (r"\b(?:am|is|are) working .{1,25}\bsince\b", "am working ... since", "have been working ... since", "present continuous + since -> present perfect continuous"),
    ],
    "tense_stative_age": [
        (r"\b(?:am|is|are) knowing\b", "am knowing", "know", "stative progressive -> simple present"),
        (r"\b(?:am|is|are) believing\b", "am believing", "believe", "stative progressive -> simple present"),
        (r"\b(?:am|is|are) needing\b", "am needing", "need", "stative progressive -> simple present"),
        (r"\b(?:have|has) \d+ years old\b", "have N years old", "am/is N years old", "PT 'tenho 28 anos' -> 'I am 28 years old' (use a person/pet subject)"),
        (r"\bHave (?:a lot of|many|several|some|two|three)\b", "Have many ...", "There are many ...", "PT 'Tem muitos...' -> 'There are many...'"),
        (r"^Is (?:important|necessary|possible|hard|easy|clear|better)\b", "Is important ...", "It is important ...", "PT dropped dummy subject 'É importante' -> 'It is important'"),
    ],
    "articles_determiners": [
        (r"\bThe (?:technology|software|communication|security|education|privacy|music|nature|life|work|automation)\b", "The <abstract noun>", "<Abstract noun> (drop 'The')", "PT generic definite article 'A tecnologia...' -> 'Technology...'"),
        (r"\ban? (?:information|advice|feedback|equipment|software|research|evidence)\b", "a/an <uncountable>", "<uncountable> / some <uncountable>", "PT 'uma informação' -> 'information' / 'a piece of information'"),
        (r"\bthe (?:Brazil|Portugal|Canada|Japan|Germany|France|California|Texas)\b", "the Brazil / the California", "Brazil / California", "PT 'o Brasil' -> 'Brazil'"),
        (r"\b(?:I|she|he|they) work(?:s)? as (?:engineer|developer|manager|designer|analyst|teacher|doctor)\b", "I/she work(s) as engineer", "I/she work(s) as an/a ...", "PT 'trabalho como engenheiro' -> 'I work as an engineer' (MUST have a human subject!)"),
    ],
    "agreement_quantifiers": [
        (r"\beverybody (?:know|want|need|think|have|are|were)\b", "everybody know/are", "everybody knows/is", "singular agreement with 'everybody'"),
        (r"\bhow much (?:people|users|bugs|tickets|servers|tasks|meetings|clients)\b", "how much <plural>", "how many <plural>", "PT 'quantas pessoas' -> 'how many people'"),
        (r"\b(?:informations|feedbacks|advices|equipments|softwares|researches)\b", "informations/feedbacks", "information/feedback", "pluralized uncountable noun (use ONLY one word, NO slash!)"),
        (r"\bpeople (?:is|was|has|wants|needs)\b", "people is", "people are", "PT 'as pessoas/a gente é' -> 'people are'"),
        (r"\bless (?:people|users|bugs|errors|tickets|meetings|clients|requests)\b", "less <countable>", "fewer <countable>", "'less' -> 'fewer' before plural countable nouns"),
    ],
    "gerund_vs_infinitive": [
        (r"\bworth to [a-z]+\b", "worth to <verb>", "worth <verb>-ing", "PT 'vale a pena ler' -> 'worth reading'"),
        (r"\benjoy(?:s|ed)? to [a-z]+\b", "enjoy to <verb>", "enjoy <verb>-ing", "gerund required after 'enjoy'"),
        (r"\bavoid(?:s|ed)? to [a-z]+\b", "avoid to <verb>", "avoid <verb>-ing", "gerund required after 'avoid'"),
        (r"\bsuggest(?:s|ed)? to [a-z]+\b", "suggest to <verb>", "suggest <verb>-ing", "gerund required after 'suggest'"),
        (r"\bconsider(?:s|ed)? to [a-z]+\b", "consider to <verb>", "consider <verb>-ing", "gerund required after 'consider'"),
        (r"\bfinish(?:ed|es)? to [a-z]+\b", "finish to <verb>", "finish <verb>-ing", "gerund required after 'finish'"),
    ],
    "word_order_adverbs": [
        (r"\bspeaks? very well English\b", "speaks very well English", "speaks English very well", "PT 'fala muito bem inglês' -> 'speaks English very well'"),
        (r"\balways (?:is|are|was|were)\b", "always is/are", "is/are always", "adverb placement after 'be'"),
        (r"\bnever (?:is|are|was|were)\b", "never is/are", "is/are never", "adverb placement after 'be'"),
        (r"\busually (?:is|are|was|were)\b", "usually is/are", "is/are usually", "adverb placement after 'be'"),
        (r"^Already (?:we|I|they|she|he)\b", "Already we ...", "We already ...", "PT 'Já nós...' -> 'We already...'"),
        (r"\blike(?:s)? very much\b", "likes very much <obj>", "really likes <obj> / likes <obj> very much", "verb + adverb + object order"),
    ],
    "deadline_time_calques": [
        (r"\buntil (?:Monday|Tuesday|Wednesday|Thursday|Friday|tomorrow|next week|the end of)\b", "until <deadline>", "by <deadline>", "PT 'até sexta' for a deadline -> 'by Friday'"),
        (r"\bneed that (?:you|he|she|they|we)\b", "need that you ...", "need you to ...", "PT 'preciso que você...' -> 'need you to...'"),
        (r"\bwant that (?:you|he|she|they|we)\b", "want that you ...", "want you to ...", "PT 'quero que você...' -> 'want you to...'"),
        (r"\bexpect that (?:you|he|she|they|we)\b", "expect that you ...", "expect you to ...", "PT 'espero que você...' -> 'expect you to...'"),
        (r"\bsuggest that (?:you|he|she|they) to\b", "suggest that you to", "suggest that you", "spurious 'to' after 'suggest that you'"),
    ],
    "register_email_slack": [
        (r"\bPlease, find attached\b", "Please, find attached", "Please find attached", "PT comma after 'Please,'"),
        (r"\bawait your return\b", "await your return", "look forward to your reply", "PT 'aguardo seu retorno' -> 'look forward to your reply'"),
        (r"\bI'm writing to inform that\b|\bI am writing to inform that\b", "writing to inform that", "writing to let you know that", "PT 'venho informar que' (missing object after 'inform')"),
        (r"\bany doubt, let me know\b|\bany doubts, let me know\b", "any doubt, let me know", "let me know if you have any questions", "PT 'qualquer dúvida, me avise'"),
        (r"\bfor (?:the|your) comprehension\b", "for your comprehension", "for your understanding", "PT 'obrigado pela compreensão' -> 'for your understanding'"),
    ],
    "pragmatics_chat_directness": [
        (r"\bin attachment\b", "in attachment", "attached", "PT 'em anexo' -> 'attached'"),
        (r"\b(?:am|I'm|'m) with (?:a )?doubt\b", "I'm with a doubt", "I have a question", "PT 'estou com uma dúvida' -> 'I have a question'"),
        (r"\bcombin(?:e|ed|ing) a time\b", "combine a time", "schedule a time", "PT 'combinar um horário' -> 'schedule / find a time'"),
        (r"\bpass you the (?:link|doc|file|details|report)\b", "pass you the link", "send you the link", "PT 'te passar o link' -> 'send you the link'"),
        (r"\bcan you give me a feedback\b", "give me a feedback", "give me feedback", "PT 'me dar um feedback' -> 'give me feedback'"),
    ],
    "mechanics_capitalization": [
        (r"\bThank's\b|\bthank's\b", "Thank's", "Thanks", "spurious apostrophe in 'Thanks'"),
        (r"\bin english\b|\bspeak(?:s|ing)? english\b", "in english / speak english", "in English / speak English", "uncapitalized language name (PT 'inglês')"),
        (r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", "monday/friday", "Monday/Friday", "uncapitalized day of week (PT 'segunda-feira')"),
        (r"\b(?:january|february|march|april|june|july|august|september|october|november|december)\b", "january/october", "January/October", "uncapitalized month name (PT 'janeiro')"),
        (r"\b i \b", " i ", " I ", "lowercase first-person pronoun 'i'"),
        (r"\bPlease, [a-z]", "Please, <verb>", "Please <verb>", "PT comma after 'Por favor,'"),
    ],
    "comparatives_numbers_dates": [
        (r"\bmore (?:cheap|fast|slow|easy|hard|big|small|good|bad|quick|simple)\b", "more cheap/fast/easy", "cheaper/faster/easier", "PT 'mais barato/rápido' -> synthetic comparative"),
        (r"\bin the day \d{1,2}\b", "in the day 15", "on the 15th", "PT 'no dia 15' -> 'on the 15th'"),
        (r"\bat \d{1,2}h(?:\d{2})?\b", "at 10h / 14h30", "at 10 a.m. / 2:30 p.m.", "PT time notation '10h' -> AmE '10 a.m.'"),
        (r"\b\d+%\s+of\s+the\s+times\b", "80% of the times", "80% of the time", "PT 'das vezes' -> 'of the time'"),
        (r"\bmost (?:big|fast|easy|cheap|good)\b", "most big/fast", "biggest/fastest", "analytic superlative -> synthetic superlative"),
    ],
}

# Compatible registers per category to avoid surreal topic-calque collisions
CATEGORY_REGISTERS: dict[str, list[str]] = {
    "false_friends_people_places": ["conversational", "business"],
    "false_friends_adjectives": ["business", "conversational", "technical"],
    "false_friends_verbs": ["business", "conversational", "technical"],
    "tech_domain_calques": ["technical", "business"],
    "light_verb_collocations": ["business", "conversational", "technical"],
    "prepositions": ["technical", "business", "conversational"],
    "prepositional_verbs_gerunds": ["technical", "business", "conversational"],
    "tense_duration_present_perfect": ["business", "technical", "conversational"],
    "tense_stative_age": ["conversational", "business"],
    "articles_determiners": ["business", "technical", "conversational"],
    "agreement_quantifiers": ["technical", "business", "conversational"],
    "gerund_vs_infinitive": ["conversational", "business", "technical"],
    "word_order_adverbs": ["business", "conversational", "technical"],
    "deadline_time_calques": ["business", "technical"],
    "register_email_slack": ["business", "technical"],
    "pragmatics_chat_directness": ["business", "technical"],
    "mechanics_capitalization": ["business", "technical", "conversational"],
    "comparatives_numbers_dates": ["business", "technical", "conversational"],
}

# Categories well-suited to corrupting arbitrary real AmE sentences in Stream 2
BACKWARD_LLM_CATEGORIES = [
    ("prepositions", "Replace ONE preposition with a CLEARLY UNGRAMMATICAL Portuguese-transfer preposition (e.g., 'in Monday', 'on June 1871', 'depends of', 'interested on', 'participate of', 'good in'). NEVER swap to another grammatical preposition like 'during'->'in'."),
    ("articles_determiners", "Delete ONE clearly required singular article ('a'/'an'/'the') before a singular countable noun OR add a clearly wrong article ('a information', 'the Brazil'). The result MUST be clearly ungrammatical."),
    ("agreement_quantifiers", "Break ONE subject-verb agreement ('the team are/the results shows/student use') OR pluralize an uncountable noun ('informations', 'equipments'). The result MUST be clearly ungrammatical."),
    ("tense_duration_present_perfect", "Introduce ONE clearly ungrammatical tense/auxiliary error (e.g., 'was build', 'did went', 'have saw', or present simple with 'since 2010'). The result MUST be clearly ungrammatical."),
    ("tense_stative_age", "Change ONE verb to an ungrammatical progressive/participle form (e.g., 'was valuing' for 'was valued', 'is knowing', 'is believing') OR drop a required auxiliary/dummy 'it'. The result MUST be clearly ungrammatical."),
    ("word_order_adverbs", "Introduce ONE clearly unnatural adverb order (move 'always'/'never'/'usually' BEFORE 'is/are/was/were', or put 'very well' before the direct object). NEVER just insert 'also'."),
    ("gerund_vs_infinitive", "Replace ONE required gerund ('-ing') with a clearly ungrammatical infinitive ('after briefly to live', 'enjoy to read', 'instead to use') or vice versa."),
    ("mechanics_capitalization", "Lowercase ONE clearly required proper noun (a month, day of week, language, country, or sentence-initial word) OR add a clearly wrong apostrophe ('Thank's')."),
    ("comparatives_numbers_dates", "Replace ONE comparative/superlative with an ungrammatical analytic form ('more big', 'more fast', 'more first', 'most cheap') OR corrupt a plural/date phrase ('80% of the times', 'in the day 15')."),
    ("prepositional_verbs_gerunds", "Corrupt ONE verb+preposition or gerund phrase into a clearly ungrammatical form ('focused in', 'instead to', 'responsible to manage', 'looking forward to meet')."),
]

TOPICS = {
    "technical": [
        "Kubernetes cluster autoscaling", "API rate limiting and retries", "PostgreSQL index migration",
        "CI/CD pipeline flakiness", "latency spike in checkout microservice", "Redis cache invalidation",
        "OAuth token refresh bug", "Docker build layer caching", "observability dashboards and alerts",
        "GraphQL schema deprecation", "Kafka consumer lag", "code review feedback on a pull request",
        "GPU memory OOM during training", "staging environment outage", "feature flag rollout",
        "unit test coverage for billing", "DNS propagation delay", "SSH key rotation",
    ],
    "business": [
        "Q3 roadmap planning", "client onboarding kickoff", "quarterly budget sign-off",
        "vendor contract renewal", "sprint retrospective action items", "hiring interview debrief",
        "product launch timeline", "customer churn analysis", "SLA incident postmortem",
        "cross-team Slack alignment", "investor update deck", "compliance audit preparation",
        "sales enablement training", "pricing tier experiment", "remote work travel policy",
        "design review feedback", "quarterly OKR scoring", "partner API integration schedule",
    ],
    "conversational": [
        "moving to a new apartment", "weekend hiking trip", "trying a new coffee shop",
        "learning to cook dinner", "commuting to the office", "booking summer flights",
        "catching up with coworkers at lunch", "buying groceries after work", "adopting a rescue dog",
        "watching a documentary", "working out at the gym", "planning a birthday dinner",
        "dealing with rainy weather", "visiting family for the holidays", "reading a sci-fi novel",
        "fixing a bike tire", "attending a local concert", "studying for a certification",
    ],
}

# Hard, realistic over-edit negatives (prevent DPO length-shortcut cheating!)
REJECTED_MODES = [
    (
        "longer_verbose",
        0.50,
        "Rewrite into ONE unnecessarily formal, wordy corporate/AI-sounding sentence (20% to 55% longer, NOT a full paragraph) while strictly preserving the exact same factual meaning.",
    ),
    (
        "same_length_paraphrase",
        0.35,
        "Rewrite into ONE sentence of roughly the SAME word count (+/- 2 words) by unnecessarily swapping natural words for stiffer synonyms or reordering clauses, keeping the exact same meaning.",
    ),
    (
        "shorter_blunt",
        0.15,
        "Rewrite into ONE slightly compressed/restructured sentence (changing at least 30% of characters via rephrasing) while keeping the core factual meaning.",
    ),
]


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_single_output(text: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if "assistantfinal" in t:
        t = t.split("assistantfinal")[-1].strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not lines:
        return ""
    out = lines[0]
    if len(out) >= 2 and out[0] == '"' and out[-1] == '"' and out.count('"') == 2:
        out = out[1:-1].strip()
    return out


def parse_json_triplet(text: str) -> dict | None:
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if "assistantfinal" in t:
        t = t.split("assistantfinal")[-1].strip()
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if all(isinstance(obj.get(k), str) and obj[k].strip() for k in ("x", "y_chosen", "y_rejected")):
            return {
                "x": " ".join(obj["x"].split()),
                "y_chosen": " ".join(obj["y_chosen"].split()),
                "y_rejected": " ".join(obj["y_rejected"].split()),
            }
    except Exception:
        return None
    return None


def fmt_chat(tokenizer, system: str, user: str) -> str:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def pick_rejected_mode(rng: random.Random) -> tuple[str, str]:
    modes = [m[0] for m in REJECTED_MODES]
    weights = [m[1] for m in REJECTED_MODES]
    instr = {m[0]: m[2] for m in REJECTED_MODES}
    chosen = rng.choices(modes, weights=weights, k=1)[0]
    return chosen, instr[chosen]


def word_diff_count(a: str, b: str) -> int:
    wa = a.split()
    wb = b.split()
    # Simple symmetric multiset + length delta proxy for surgicalness
    from collections import Counter
    ca, cb = Counter(wa), Counter(wb)
    return sum((ca - cb).values()) + sum((cb - ca).values())


def is_clean_seed_hygienic(text: str) -> bool:
    t = text.strip()
    if len(t.split()) < 7 or len(t.split()) > 55:
        return False
    if re.search(r"\s\d{1,2}\.$", t):  # trailing bullet list number like "solutions 4."
        return False
    if re.search(r"\b([a-zA-Z]{2,}(?:\s+[a-zA-Z]{2,})?)\s+\1\b", t, flags=re.IGNORECASE):
        return False
    if t.count("(") != t.count(")") or t.count('"') % 2 != 0:
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_forward", type=int, default=8000)
    ap.add_argument("--n_backward_llm", type=int, default=5000)
    ap.add_argument("--n_identity", type=int, default=9000)
    ap.add_argument("--n_gec_rejected", type=int, default=12000)
    ap.add_argument("--max_model_len", type=int, default=1536)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    data_dir = pathlib.Path(args.data_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_seeds_raw = load_jsonl(data_dir / "train_pools/clean_ame_seeds_train.jsonl")
    clean_seeds = [r for r in clean_seeds_raw if is_clean_seed_hygienic(r["text"])]
    bw_rule_pairs = load_jsonl(data_dir / "train_pools/backward_calque_train.jsonl")
    wi_train = load_jsonl(data_dir / "train_pools/wi_train_ame.jsonl")
    fce_train = load_jsonl(data_dir / "train_pools/fce_train_ame.jsonl")

    # Separate clean_seeds by doc_id into strictly disjoint sub-pools
    bw_used_ids = {r["id"].replace("bw_", "", 1) for r in bw_rule_pairs}
    unused_clean = [r for r in clean_seeds if r["id"] not in bw_used_ids]
    by_doc: dict[str, list[dict]] = {}
    for r in unused_clean:
        by_doc.setdefault(r.get("doc_id", r["id"]), []).append(r)
    doc_keys = sorted(by_doc.keys())
    rng.shuffle(doc_keys)
    backward_llm_seeds: list[dict] = []
    identity_seeds: list[dict] = []
    for dk in doc_keys:
        if len(backward_llm_seeds) < args.n_backward_llm:
            backward_llm_seeds.extend(by_doc[dk])
        elif len(identity_seeds) < args.n_identity:
            identity_seeds.extend(by_doc[dk])
    backward_llm_seeds = backward_llm_seeds[: args.n_backward_llm]
    identity_seeds = identity_seeds[: args.n_identity]

    print(
        f"[Synth] Pools: forward={args.n_forward}, bw_rule={len(bw_rule_pairs)}, "
        f"bw_llm={len(backward_llm_seeds)}, identity={len(identity_seeds)}, gec_rej={args.n_gec_rejected}",
        flush=True,
    )

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    tok = llm.get_tokenizer()
    print(f"[Synth] Loaded {args.model} in {time.perf_counter()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # STREAM 1: Pattern-Verified Forward PT-EN Calque Triplets
    # ------------------------------------------------------------------
    fwd_out_path = out_dir / "raw_forward_calques.jsonl"
    if fwd_out_path.exists() and fwd_out_path.stat().st_size > 1000:
        fwd_rows = load_jsonl(fwd_out_path)
        print(f"[Synth] Stream 1 resumed from {fwd_out_path}: {len(fwd_rows)} rows", flush=True)
    else:
        print(f"[Synth] Stream 1: Generating {args.n_forward} pattern-verified forward PT-EN calque triplets...", flush=True)
        fwd_sys = (
            "You are an expert American English editor and Brazilian Portuguese bilingual linguist. "
            "Return ONLY a single valid JSON object with keys \"x\", \"y_chosen\", and \"y_rejected\". "
            "No markdown fences, no commentary."
        )
        cats = list(CALQUE_PATTERNS.keys())
        fwd_meta = []
        fwd_prompts = []
        for i in range(args.n_forward):
            cat = cats[i % len(cats)]
            pat_regex, wrong_disp, fix_disp, hint = rng.choice(CALQUE_PATTERNS[cat])
            allowed_regs = CATEGORY_REGISTERS.get(cat, ["technical", "business", "conversational"])
            reg = rng.choice(allowed_regs)
            topic = rng.choice(TOPICS[reg])
            word_target = rng.randint(10, 26)
            rej_mode, rej_instr = pick_rejected_mode(rng)
            user = (
                f"Write ONE original, realistic, coherent English sentence (~{word_target} words) in a {reg} register "
                f"about \"{topic}\", written by a Brazilian Portuguese speaker.\n"
                f"REQUIRED error to include verbatim in x: \"{wrong_disp}\" -> minimal AmE fix \"{fix_disp}\" ({hint}).\n"
                f"STRICT RULES:\n"
                f"1. x MUST be a natural, realistic sentence that literally contains the awkward/incorrect phrase \"{wrong_disp}\" in a context where it is genuinely unnatural or wrong in American English. NEVER include slashes like 'informations/feedbacks'.\n"
                f"2. y_chosen MUST be 100% grammatical, idiomatic American English (preserve verb tenses and direct objects cleanly!) fixing ONLY that error. Keep EVERY OTHER WORD identical to x! Do NOT swap synonyms or rephrase clean parts.\n"
                f"3. y_rejected: {rej_instr}\n"
                f"Return JSON only: {{\"x\": ..., \"y_chosen\": ..., \"y_rejected\": ...}}"
            )
            fwd_meta.append(
                {
                    "id": f"fwd_{i}",
                    "doc_id": f"fwd_{i}",
                    "source": "forward_teacher",
                    "category": cat,
                    "pattern_regex": pat_regex,
                    "pattern_wrong": wrong_disp,
                    "register": reg,
                    "rejected_mode": rej_mode,
                }
            )
            fwd_prompts.append(fmt_chat(tok, fwd_sys, user))

        sp_fwd = SamplingParams(temperature=0.82, top_p=0.95, max_tokens=220)
        t1 = time.perf_counter()
        fwd_outs = llm.generate(fwd_prompts, sp_fwd)
        fwd_rows = []
        drop_parse, drop_pat, drop_wide = 0, 0, 0
        for meta, out in zip(fwd_meta, fwd_outs):
            parsed = parse_json_triplet(out.outputs[0].text)
            if parsed is None or parsed["x"] == parsed["y_chosen"]:
                drop_parse += 1
                continue
            pat = re.compile(meta["pattern_regex"], flags=0 if meta["category"] == "mechanics_capitalization" else re.IGNORECASE)
            # Programmatic verification: target calque MUST be present in x and REMOVED in y_chosen!
            if not pat.search(parsed["x"]) or pat.search(parsed["y_chosen"]):
                drop_pat += 1
                continue
            # Ensure surgical edit (avoid teacher rewriting half the sentence in y_chosen or copying slash hints)
            if word_diff_count(parsed["x"], parsed["y_chosen"]) > 8:
                drop_wide += 1
                continue
            if "/" in meta["pattern_wrong"] and "/" in parsed["x"]:
                drop_pat += 1
                continue
            rec = {k: v for k, v in meta.items() if k != "pattern_regex"}
            fwd_rows.append({**rec, **parsed, "is_clean": False})
        write_jsonl(fwd_out_path, fwd_rows)
        print(
            f"[Synth] Stream 1 done in {time.perf_counter()-t1:.1f}s: {len(fwd_rows)} verified "
            f"(drops: parse={drop_parse}, pattern_miss={drop_pat}, too_wide={drop_wide})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # STREAM 2: Backward LLM PT-EN Corruption on Real AmE Seeds
    # ------------------------------------------------------------------
    bw_pre_path = out_dir / "raw_backward_llm_pre_rej.jsonl"
    if bw_pre_path.exists() and bw_pre_path.stat().st_size > 1000:
        bw_llm_rows = load_jsonl(bw_pre_path)
        print(f"[Synth] Stream 2 resumed from {bw_pre_path}: {len(bw_llm_rows)} rows", flush=True)
    else:
        print(f"[Synth] Stream 2: Backward-corrupting {len(backward_llm_seeds)} real AmE seeds...", flush=True)
        bw_sys = (
            "You simulate realistic Brazilian Portuguese L2 English errors on natural American English sentences. "
            "Introduce 1 subtle, realistic grammatical or preposition/article/tense/order error matching the instruction "
            "while keeping ALL other words verbatim. Never paraphrase. Return ONLY the corrupted sentence."
        )
        bw_llm_meta = []
        bw_llm_prompts = []
        for i, seed_row in enumerate(backward_llm_seeds):
            cat, cat_instr = BACKWARD_LLM_CATEGORIES[i % len(BACKWARD_LLM_CATEGORIES)]
            user = (
                f"Instruction: {cat_instr}\n"
                f"Original clean sentence: {seed_row['text']}\n"
                f"Corrupted sentence (must change ONLY 1-3 words; keep everything else identical):"
            )
            bw_llm_meta.append(
                {
                    "id": f"bwllm_{seed_row['id']}",
                    "doc_id": seed_row["doc_id"],
                    "source": f"backward_llm_{seed_row['source']}",
                    "register": seed_row["register"],
                    "category": cat,
                    "y_chosen": seed_row["text"],
                    "is_clean": False,
                }
            )
            bw_llm_prompts.append(fmt_chat(tok, bw_sys, user))

        sp_bw = SamplingParams(temperature=0.70, top_p=0.92, max_tokens=120)
        t2 = time.perf_counter()
        bw_outs = llm.generate(bw_llm_prompts, sp_bw)
        bw_llm_rows = []
        for meta, out in zip(bw_llm_meta, bw_outs):
            x_cor = clean_single_output(out.outputs[0].text)
            if not x_cor or x_cor == meta["y_chosen"]:
                continue
            if word_diff_count(x_cor, meta["y_chosen"]) > 8:
                continue
            if "also" in x_cor.lower().split() and "also" not in meta["y_chosen"].lower().split():
                continue
            bw_llm_rows.append({**meta, "x": x_cor})
        write_jsonl(bw_pre_path, bw_llm_rows)
        print(f"[Synth] Stream 2 done in {time.perf_counter()-t2:.1f}s: {len(bw_llm_rows)} valid backward LLM pairs", flush=True)

    # ------------------------------------------------------------------
    # STREAM 3: Realistic Over-Edited Hard Negatives (y_rejected)
    # ------------------------------------------------------------------
    # Keep full sentences (>=6 words) from W&I + FCE
    gec_all = [r for r in (wi_train + fce_train) if len(r["x"].split()) >= 6]
    rng.shuffle(gec_all)
    gec_for_rej = gec_all[: args.n_gec_rejected]

    need_rej: list[tuple[str, dict]] = []
    for r in identity_seeds:
        need_rej.append(
            (
                "identity",
                {
                    "id": f"id_{r['id']}",
                    "doc_id": r["doc_id"],
                    "source": f"identity_{r['source']}",
                    "register": r["register"],
                    "category": "clean_identity",
                    "x": r["text"],
                    "y_chosen": r["text"],
                    "is_clean": True,
                },
            )
        )
    for r in bw_rule_pairs:
        need_rej.append(("bw_rule", r))
    for r in bw_llm_rows:
        need_rej.append(("bw_llm", r))
    for r in gec_for_rej:
        need_rej.append(("gec", r))

    print(f"[Synth] Stream 3: Generating realistic y_rejected over-edits for {len(need_rej)} examples...", flush=True)
    rej_sys = (
        "You generate realistic negative preference examples showing unnecessary over-editing. "
        "Rewrite the given sentence into ONE single sentence according to the instruction while preserving "
        "its exact factual meaning. Never add commentary or multiple sentences. Return ONLY the rewritten sentence."
    )
    rej_prompts = []
    rej_modes = []
    for bucket, rec in need_rej:
        mode, instr = pick_rejected_mode(rng)
        rej_modes.append(mode)
        user = f"Instruction: {instr}\nSentence: {rec['y_chosen']}\nOver-edited rewrite:"
        rej_prompts.append(fmt_chat(tok, rej_sys, user))

    sp_rej = SamplingParams(temperature=0.78, top_p=0.95, max_tokens=110)
    t3 = time.perf_counter()
    rej_outs = llm.generate(rej_prompts, sp_rej)

    buckets: dict[str, list[dict]] = {"identity": [], "bw_rule": [], "bw_llm": [], "gec": []}
    for (bucket, rec), mode, out in zip(need_rej, rej_modes, rej_outs):
        y_rej = clean_single_output(out.outputs[0].text)
        if not y_rej:
            continue
        buckets[bucket].append({**rec, "y_rejected": y_rej, "rejected_mode": mode})

    write_jsonl(out_dir / "raw_identity.jsonl", buckets["identity"])
    write_jsonl(out_dir / "raw_backward_rule.jsonl", buckets["bw_rule"])
    write_jsonl(out_dir / "raw_backward_llm.jsonl", buckets["bw_llm"])
    write_jsonl(out_dir / "raw_gec_triplets.jsonl", buckets["gec"])

    total_sec = time.perf_counter() - t0
    stats = {
        "model": args.model,
        "total_sec": round(total_sec, 1),
        "raw_forward_calques": len(fwd_rows),
        "raw_backward_rule": len(buckets["bw_rule"]),
        "raw_backward_llm": len(buckets["bw_llm"]),
        "raw_identity": len(buckets["identity"]),
        "raw_gec_triplets": len(buckets["gec"]),
    }
    (out_dir / "synth_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[Synth] ALL DONE:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
