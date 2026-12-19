"""18-category Brazilian Portuguese / Romance-to-English calque taxonomy, 36 seed triplets,
and deterministic rule-based backward corruption engine for clean AmE seeds."""

import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CalqueTriplet:
    category: str
    register: str
    x: str
    y_chosen: str
    y_rejected: str


CATEGORIES = [
    "false_friends_people_places",
    "false_friends_adjectives",
    "false_friends_verbs",
    "tech_domain_calques",
    "light_verb_collocations",
    "prepositions",
    "prepositional_verbs_gerunds",
    "tense_duration_present_perfect",
    "tense_stative_age",
    "articles_determiners",
    "agreement_quantifiers",
    "gerund_vs_infinitive",
    "word_order_adverbs",
    "deadline_time_calques",
    "register_email_slack",
    "pragmatics_chat_directness",
    "mechanics_capitalization",
    "comparatives_numbers_dates",
]

CATEGORY_DESCRIPTIONS = {
    "false_friends_people_places": "PT-EN lexical false friends for people/places (library/bookstore, parents/relatives, college/faculty, office/escritório, college/colégio)",
    "false_friends_adjectives": "PT-EN false-friend adjectives (sensible/sensitive, sympathetic/friendly, actual/current, particular/private, compromised/committed)",
    "false_friends_verbs": "PT-EN false-friend verbs (pretend/intend, realize/carry out, push/pull, assist/attend, support/tolerate, attend/assist, resume/summarize)",
    "tech_domain_calques": "Engineering/tech PT calques ('server fell'/went down, 'subir'/upload or deploy, 'rodar'/run, 'suportar'/tolerate, 'derrubar'/bring down, 'travar'/freeze)",
    "light_verb_collocations": "Light-verb transfers ('make a question'/ask, 'give a look'/take a look, 'take a decision'/make a decision, 'do a party'/throw a party, 'make a mistake/call')",
    "prepositions": "Preposition calques ('depends of'/on, 'in the weekend'/on, 'married with'/to, 'consist in'/of, 'arrive in/at', 'explain me'/explain to me, 'participate of'/in)",
    "prepositional_verbs_gerunds": "Prepositional verb + gerund calques ('thinking in doing'/of doing, 'dream with'/of, 'focused in'/on, 'interested on'/in, 'responsible for to do')",
    "tense_duration_present_perfect": "Present simple instead of present perfect for ongoing duration ('I work here since 2021'/I've worked, 'I have 15 years of experience in the area'/in this field)",
    "tense_stative_age": "Progressive on stative verbs & 'have' for age/existence ('I am knowing'/I know, 'I have 25 years old'/I'm 25, 'have many bugs'/there are many bugs)",
    "articles_determiners": "Overused definite articles before generic/abstract nouns or wrong indefinite/mass nouns ('The technology is changing', 'a information', 'an advice', 'the life')",
    "agreement_quantifiers": "Subject-verb agreement with indefinites & countable/uncountable quantifiers ('everybody know', 'how much people', 'less bugs'/fewer, 'informations', 'feedbacks')",
    "gerund_vs_infinitive": "Infinitive instead of gerund or vice versa ('worth to read'/worth reading, 'enjoy to work'/working, 'avoid to deploy'/avoiding, 'suggest to use'/using)",
    "word_order_adverbs": "Adverb/object placement from Romance syntax ('speaks very well English', 'always is late', 'already we shipped', 'also I think')",
    "deadline_time_calques": "Deadline 'until' vs 'by' & 'that'-clause subjunctive transfer ('until Friday'/by Friday, 'I need that you approve'/I need you to approve, 'want that he sends')",
    "register_email_slack": "Stiff/literal translated email & Slack openings ('Please, find attached the report', 'I'm writing to inform that', 'I await your return', 'Best regards' misuse)",
    "pragmatics_chat_directness": "Literal chat expressions ('in attachment'/attached, 'I'm with doubt'/I have a question, 'combine a time'/set up a time, 'pass you the link'/send you)",
    "mechanics_capitalization": "PT-EN punctuation/capitalization slips ('Thank's', lowercase 'i', uncapitalized language/weekday names like 'english'/'monday', comma after 'Please,')",
    "comparatives_numbers_dates": "Double/analytic comparatives & Brazilian date/time formatting ('more cheap'/cheaper, 'less people'/fewer, 'in the day 15 at 10h'/on the 15th at 10 a.m.)",
}

SEED_TRIPLETS: list[CalqueTriplet] = [
    # 1. false_friends_people_places
    CalqueTriplet("false_friends_people_places", "conversational",
        "I bought the book at the library.",
        "I bought the book at the bookstore.",
        "I acquired the book from a retail establishment that sells books."),
    CalqueTriplet("false_friends_people_places", "conversational",
        "All my parents came to the party.",
        "All my relatives came to the party.",
        "Every member of my extended family attended the celebration."),
    # 2. false_friends_adjectives
    CalqueTriplet("false_friends_adjectives", "business",
        "This is a sensible topic for the whole team.",
        "This is a sensitive topic for the whole team.",
        "This particular subject is a delicate matter that affects the entire team."),
    CalqueTriplet("false_friends_adjectives", "business",
        "My manager is very sympathetic.",
        "My manager is very friendly.",
        "My manager is an exceptionally approachable and personable individual."),
    # 3. false_friends_verbs
    CalqueTriplet("false_friends_verbs", "business",
        "I pretend to finish the report by Friday.",
        "I intend to finish the report by Friday.",
        "My intention is to complete the report by the end of the week."),
    CalqueTriplet("false_friends_verbs", "technical",
        "We need to realize the migration this week.",
        "We need to carry out the migration this week.",
        "It is essential that we undertake the execution of the migration during the current week."),
    # 4. tech_domain_calques
    CalqueTriplet("tech_domain_calques", "technical",
        "The server fell yesterday during the deploy.",
        "The server went down yesterday during the deploy.",
        "Yesterday, during the deployment process, the server experienced an outage."),
    CalqueTriplet("tech_domain_calques", "technical",
        "I can't support this latency anymore.",
        "I can't tolerate this latency anymore.",
        "I am no longer capable of enduring this level of latency."),
    # 5. light_verb_collocations
    CalqueTriplet("light_verb_collocations", "technical",
        "I need to make a question about the API.",
        "I need to ask a question about the API.",
        "I would like to inquire regarding the application programming interface."),
    CalqueTriplet("light_verb_collocations", "technical",
        "Can you give a look in the pull request?",
        "Can you take a look at the pull request?",
        "Could you please examine the pull request at your earliest convenience?"),
    # 6. prepositions
    CalqueTriplet("prepositions", "technical",
        "The deploy depends of the API key.",
        "The deploy depends on the API key.",
        "The successful deployment is contingent upon the availability of the API key."),
    CalqueTriplet("prepositions", "technical",
        "We usually deploy in the weekend.",
        "We usually deploy on the weekend.",
        "Deployments typically take place by us over the course of the weekend."),
    # 7. prepositional_verbs_gerunds
    CalqueTriplet("prepositional_verbs_gerunds", "technical",
        "I'm thinking in doing a refactor.",
        "I'm thinking of doing a refactor.",
        "I am currently contemplating the possibility of undertaking a refactoring effort."),
    CalqueTriplet("prepositional_verbs_gerunds", "conversational",
        "I dream with working abroad.",
        "I dream of working abroad.",
        "Working in a foreign country is something I aspire to achieve in the future."),
    # 8. tense_duration_present_perfect
    CalqueTriplet("tense_duration_present_perfect", "business",
        "I work at this company since 2021.",
        "I've worked at this company since 2021.",
        "I have been employed by this organization continuously beginning in the year 2021."),
    CalqueTriplet("tense_duration_present_perfect", "business",
        "I have 15 years of experience in the area.",
        "I have 15 years of experience in this field.",
        "Throughout the course of my career, I have accumulated a decade and a half of experience."),
    # 9. tense_stative_age
    CalqueTriplet("tense_stative_age", "technical",
        "I am knowing the new system now.",
        "I know the new system now.",
        "At this moment in time, I have become acquainted with the new system."),
    CalqueTriplet("tense_stative_age", "conversational",
        "I have 25 years old.",
        "I'm 25 years old.",
        "My current age is twenty-five years."),
    # 10. articles_determiners
    CalqueTriplet("articles_determiners", "conversational",
        "The technology is changing fast.",
        "Technology is changing fast.",
        "The world of technology is currently undergoing rapid transformation."),
    CalqueTriplet("articles_determiners", "technical",
        "I need a information about the release.",
        "I need some information about the release.",
        "I would appreciate receiving informational details regarding the release."),
    # 11. agreement_quantifiers
    CalqueTriplet("agreement_quantifiers", "business",
        "Everybody know the process.",
        "Everybody knows the process.",
        "The process is known to all individuals."),
    CalqueTriplet("agreement_quantifiers", "business",
        "How much people are in the meeting?",
        "How many people are in the meeting?",
        "Could you tell me the total number of attendees in the meeting?"),
    # 12. gerund_vs_infinitive
    CalqueTriplet("gerund_vs_infinitive", "technical",
        "It's worth to read the documentation.",
        "It's worth reading the documentation.",
        "Reading the documentation is a worthwhile use of your time."),
    CalqueTriplet("gerund_vs_infinitive", "business",
        "I enjoy to work with this team.",
        "I enjoy working with this team.",
        "Working alongside this team is something I derive enjoyment from."),
    # 13. word_order_adverbs
    CalqueTriplet("word_order_adverbs", "conversational",
        "He speaks very well English.",
        "He speaks English very well.",
        "His command of the English language is of a very high standard."),
    CalqueTriplet("word_order_adverbs", "business",
        "She always is late for the standup.",
        "She is always late for the standup.",
        "It is a consistent pattern that she arrives tardily to the daily standup meeting."),
    # 14. deadline_time_calques
    CalqueTriplet("deadline_time_calques", "business",
        "We need to take a decision until Friday.",
        "We need to make a decision by Friday.",
        "It is necessary for us to reach a decision no later than the end of the week."),
    CalqueTriplet("deadline_time_calques", "technical",
        "I need that you approve this PR until tomorrow.",
        "I need you to approve this PR by tomorrow.",
        "I would like to request that you kindly provide your approval for this pull request no later than tomorrow."),
    # 15. register_email_slack
    CalqueTriplet("register_email_slack", "business",
        "Please, find attached the report.",
        "Please find the report attached.",
        "The report you requested has been attached to this message for your review."),
    CalqueTriplet("register_email_slack", "technical",
        "I'm writing to inform that the deploy failed.",
        "Quick update: the deploy failed.",
        "I am writing this message for the purpose of informing you of a deployment failure."),
    # 16. pragmatics_chat_directness
    CalqueTriplet("pragmatics_chat_directness", "business",
        "I'm sending the file in attachment.",
        "I've attached the file.",
        "Please be advised that the file in question has been included as an attachment to this message."),
    CalqueTriplet("pragmatics_chat_directness", "business",
        "I'm with doubt about the timeline.",
        "I have a question about the timeline.",
        "I am somewhat uncertain regarding the proposed project timeline."),
    # 17. mechanics_capitalization
    CalqueTriplet("mechanics_capitalization", "technical",
        "Thank's for the update, i will check the logs.",
        "Thanks for the update, I'll check the logs.",
        "I appreciate you providing the update, and I will proceed to examine the logs."),
    CalqueTriplet("mechanics_capitalization", "technical",
        "Please, review the english documentation.",
        "Please review the English documentation.",
        "Kindly review the documentation written in the English language."),
    # 18. comparatives_numbers_dates
    CalqueTriplet("comparatives_numbers_dates", "technical",
        "This approach is more cheap and less people use it.",
        "This approach is cheaper and fewer people use it.",
        "This particular approach is considerably more inexpensive, and a smaller number of individuals utilize it."),
    CalqueTriplet("comparatives_numbers_dates", "business",
        "Let's meet in the day 15 at 10h.",
        "Let's meet on the 15th at 10 a.m.",
        "I would like to propose that we convene on the fifteenth day of the month at ten o'clock in the morning."),
]


# Deterministic rule-based backward corruption patterns (clean AmE -> authentic PT-EN calque).
# Each rule is (category, compiled_regex, replacement_string).
# Crucially, rules also include DELETION corruptions (so y_chosen is LONGER than x,
# preventing DPO from learning a "shorter is always preferred" length bias!).
BACKWARD_RULES: list[tuple[str, re.Pattern, str]] = [
    # Prepositions
    ("prepositions", re.compile(r"\bdepends on\b"), "depends of"),
    ("prepositions", re.compile(r"\bdepend on\b"), "depend of"),
    ("prepositions", re.compile(r"\bdepending on\b"), "depending of"),
    ("prepositions", re.compile(r"\bconsists of\b"), "consists in"),
    ("prepositions", re.compile(r"\bconsist of\b"), "consist in"),
    ("prepositions", re.compile(r"\bon the weekend\b"), "in the weekend"),
    ("prepositions", re.compile(r"\bmarried to\b"), "married with"),
    ("prepositions", re.compile(r"\bparticipate in\b"), "participate of"),
    ("prepositions", re.compile(r"\bparticipated in\b"), "participated of"),
    ("prepositions", re.compile(r"\bexplain to me\b"), "explain me"),
    ("prepositions", re.compile(r"\bexplained to me\b"), "explained me"),
    ("prepositions", re.compile(r"\blistening to\b"), "listening"),
    ("prepositions", re.compile(r"\bwait for\b"), "wait"),
    ("prepositions", re.compile(r"\binterested in\b"), "interested on"),
    ("prepositions", re.compile(r"\bfocused on\b"), "focused in"),
    ("prepositions", re.compile(r"\bbased on\b"), "based in"),
    ("prepositions", re.compile(r"\bresponsible for\b"), "responsible by"),
    # Prepositional verbs & gerunds
    ("prepositional_verbs_gerunds", re.compile(r"\bthinking of ([a-z]+ing)\b"), r"thinking in \1"),
    ("prepositional_verbs_gerunds", re.compile(r"\bthinking about ([a-z]+ing)\b"), r"thinking in \1"),
    ("prepositional_verbs_gerunds", re.compile(r"\bdream of ([a-z]+ing)\b"), r"dream with \1"),
    ("prepositional_verbs_gerunds", re.compile(r"\bcapable of ([a-z]+ing)\b"), r"capable to \1"),
    ("prepositional_verbs_gerunds", re.compile(r"\btired of ([a-z]+ing)\b"), r"tired to \1"),
    # Light-verb collocations
    ("light_verb_collocations", re.compile(r"\bask a question\b"), "make a question"),
    ("light_verb_collocations", re.compile(r"\bask questions\b"), "make questions"),
    ("light_verb_collocations", re.compile(r"\bmake a decision\b"), "take a decision"),
    ("light_verb_collocations", re.compile(r"\bmade a decision\b"), "took a decision"),
    ("light_verb_collocations", re.compile(r"\bmaking a decision\b"), "taking a decision"),
    ("light_verb_collocations", re.compile(r"\btake a look at\b"), "give a look in"),
    ("light_verb_collocations", re.compile(r"\bdo research\b"), "make research"),
    ("light_verb_collocations", re.compile(r"\bpay attention\b"), "give attention"),
    # False friends (verbs / adjectives / people)
    ("false_friends_adjectives", re.compile(r"\bcurrently\b"), "actually"),
    ("false_friends_adjectives", re.compile(r"\bCurrently\b"), "Actually"),
    ("false_friends_adjectives", re.compile(r"\bsensitive\b"), "sensible"),
    ("false_friends_adjectives", re.compile(r"\bcurrent\b"), "actual"),
    ("false_friends_verbs", re.compile(r"\bintend to\b"), "pretend to"),
    ("false_friends_verbs", re.compile(r"\bintends to\b"), "pretends to"),
    ("false_friends_verbs", re.compile(r"\bcarry out\b"), "realize"),
    ("false_friends_verbs", re.compile(r"\bsummarize\b"), "resume"),
    ("false_friends_verbs", re.compile(r"\btolerate\b"), "support"),
    ("false_friends_people_places", re.compile(r"\bbookstore\b"), "library"),
    ("false_friends_people_places", re.compile(r"\brelatives\b"), "parents"),
    # Tech / domain calques
    ("tech_domain_calques", re.compile(r"\bwent down\b"), "fell"),
    ("tech_domain_calques", re.compile(r"\bgo down\b"), "fall"),
    ("tech_domain_calques", re.compile(r"\bin this field\b"), "in the area"),
    ("tech_domain_calques", re.compile(r"\bin the field\b"), "in the area"),
    # Articles & mass nouns (includes deletions so y_chosen > x!)
    ("articles_determiners", re.compile(r"\bsome information\b"), "a information"),
    ("articles_determiners", re.compile(r"\binformation\b"), "informations"),
    ("articles_determiners", re.compile(r"\bfeedback\b"), "feedbacks"),
    ("articles_determiners", re.compile(r"\badvice\b"), "an advice"),
    ("articles_determiners", re.compile(r"\bequipment\b"), "equipments"),
    ("articles_determiners", re.compile(r"\bsoftware\b"), "softwares"),
    ("articles_determiners", re.compile(r"\bThis is a ([b-df-hj-np-tv-z][a-z]+)\b"), r"This is \1"),
    ("articles_determiners", re.compile(r"\bIt is a ([b-df-hj-np-tv-z][a-z]+)\b"), r"It is \1"),
    ("articles_determiners", re.compile(r"\bI have a ([b-df-hj-np-tv-z][a-z]+)\b"), r"I have \1"),
    # Agreement & quantifiers
    ("agreement_quantifiers", re.compile(r"\bhow many\b"), "how much"),
    ("agreement_quantifiers", re.compile(r"\bHow many\b"), "How much"),
    ("agreement_quantifiers", re.compile(r"\bfewer ([a-z]+s)\b"), r"less \1"),
    ("agreement_quantifiers", re.compile(r"\beverybody knows\b"), "everybody know"),
    ("agreement_quantifiers", re.compile(r"\beveryone knows\b"), "everyone know"),
    ("agreement_quantifiers", re.compile(r"\bpeople are\b"), "people is"),
    ("agreement_quantifiers", re.compile(r"\bthere are many\b"), "have many"),
    ("agreement_quantifiers", re.compile(r"\bThere are many\b"), "Have many"),
    # Gerund vs infinitive
    ("gerund_vs_infinitive", re.compile(r"\bworth reading\b"), "worth to read"),
    ("gerund_vs_infinitive", re.compile(r"\benjoy working\b"), "enjoy to work"),
    ("gerund_vs_infinitive", re.compile(r"\benjoy using\b"), "enjoy to use"),
    ("gerund_vs_infinitive", re.compile(r"\bavoid using\b"), "avoid to use"),
    ("gerund_vs_infinitive", re.compile(r"\bsuggest using\b"), "suggest to use"),
    ("gerund_vs_infinitive", re.compile(r"\bfinished writing\b"), "finished to write"),
    # Deadline & time calques
    ("deadline_time_calques", re.compile(r"\bby Friday\b"), "until Friday"),
    ("deadline_time_calques", re.compile(r"\bby Monday\b"), "until Monday"),
    ("deadline_time_calques", re.compile(r"\bby tomorrow\b"), "until tomorrow"),
    ("deadline_time_calques", re.compile(r"\bby the end of\b"), "until the end of"),
    ("deadline_time_calques", re.compile(r"\bneed you to ([a-z]+)\b"), r"need that you \1"),
    ("deadline_time_calques", re.compile(r"\bwant you to ([a-z]+)\b"), r"want that you \1"),
    # Word order & adverbs
    ("word_order_adverbs", re.compile(r"\bis always\b"), "always is"),
    ("word_order_adverbs", re.compile(r"\bis usually\b"), "usually is"),
    ("word_order_adverbs", re.compile(r"\bis often\b"), "often is"),
    ("word_order_adverbs", re.compile(r"\bcan also\b"), "also can"),
    # Tense: duration & stative
    ("tense_duration_present_perfect", re.compile(r"\bhave worked\b(?=[^.]*\bsince\b)"), "work"),
    ("tense_duration_present_perfect", re.compile(r"\bhave lived\b(?=[^.]*\bsince\b)"), "live"),
    ("tense_duration_present_perfect", re.compile(r"\bhave been using\b(?=[^.]*\bsince\b)"), "use"),
    ("tense_duration_present_perfect", re.compile(r"\bhas been working\b(?=[^.]*\bsince\b)"), "works"),
    # Mechanics & capitalization
    ("mechanics_capitalization", re.compile(r"\bThanks\b"), "Thank's"),
    ("mechanics_capitalization", re.compile(r"\bEnglish\b"), "english"),
    ("mechanics_capitalization", re.compile(r"\bPlease ([a-z]+)\b"), r"Please, \1"),
    # Insertion-required missing auxiliary/copula (guarantees y_chosen longer than x!)
    ("tense_stative_age", re.compile(r"\bI am interested\b"), "I interested"),
    ("tense_stative_age", re.compile(r"\bIt is important\b"), "Is important"),
    ("tense_stative_age", re.compile(r"\bIt is possible\b"), "Is possible"),
    ("tense_stative_age", re.compile(r"\bIt is necessary\b"), "Is necessary"),
    # Comparatives
    ("comparatives_numbers_dates", re.compile(r"\bcheaper\b"), "more cheap"),
    ("comparatives_numbers_dates", re.compile(r"\beasier\b"), "more easy"),
    ("comparatives_numbers_dates", re.compile(r"\bfaster\b"), "more fast"),
    ("comparatives_numbers_dates", re.compile(r"\bsimpler\b"), "more simple"),
]


# Opt-in extended PT-EN backward corruption rules curated from the earlier
# pasqualina PT-EN mistake catalogue (amphetamarina/pasqualina docs/03-brazilian-english-mistakes.md).
# Kept separate from BACKWARD_RULES so frozen eval generation (pt_en_calque_test)
# remains unchanged; enable for training pools via apply_backward_corruption(..., include_extended=True).
# Only unambiguous phrase-level patterns are included (no bare-word false friends).
EXTENDED_BACKWARD_RULES: list[tuple[str, re.Pattern, str]] = [
    # Anchored false friends (verbs / adjectives / nouns)
    ("false_friends_verbs", re.compile(r"\badmit the mistake\b"), "assume the mistake"),
    ("false_friends_verbs", re.compile(r"\bbring the meeting forward\b"), "anticipate the meeting"),
    ("false_friends_verbs", re.compile(r"\bgive the book back\b"), "devolve the book"),
    ("false_friends_verbs", re.compile(r"\bmanufacture cars\b"), "fabricate cars"),
    ("false_friends_verbs", re.compile(r"\battend a lecture\b"), "assist a lecture"),
    ("false_friends_verbs", re.compile(r"\bearn money\b"), "win money"),
    ("false_friends_verbs", re.compile(r"\bgain weight\b"), "win weight"),
    ("false_friends_verbs", re.compile(r"\bgain experience\b"), "win experience"),
    ("false_friends_verbs", re.compile(r"\bmissed the bus\b"), "lost the bus"),
    ("false_friends_verbs", re.compile(r"\bwaste time\b"), "lose time"),
    ("false_friends_verbs", re.compile(r"\bwastes time\b"), "loses time"),
    ("false_friends_verbs", re.compile(r"\blend me\b"), "borrow me"),
    ("false_friends_adjectives", re.compile(r"\bprivate school\b"), "particular school"),
    ("false_friends_adjectives", re.compile(r"\bgot angry with me\b"), "got brave with me"),
    ("false_friends_people_places", re.compile(r"\bcar factory\b"), "car fabric"),
    ("false_friends_people_places", re.compile(r"\bfor your convenience\b"), "for your commodity"),
    ("false_friends_people_places", re.compile(r"\bfor your review\b"), "for your appreciation"),
    ("false_friends_people_places", re.compile(r"\btook the exam\b"), "made the contest"),
    ("false_friends_people_places", re.compile(r"\bgood news\b"), "good notices"),
    ("false_friends_people_places", re.compile(r"\bwatch the soap opera\b"), "watch the novel"),
    ("false_friends_people_places", re.compile(r"\bfinancial loss\b"), "financial prejudice"),
    ("false_friends_people_places", re.compile(r"\bsummary of the\b"), "resume of the"),
    ("false_friends_people_places", re.compile(r"\bissuance of the invoice\b"), "emission of the invoice"),
    # Light-verb collocations & state calques (fazer / dar / ter / ficar)
    ("light_verb_collocations", re.compile(r"\bthrow a party\b"), "make a party"),
    ("light_verb_collocations", re.compile(r"\btake a course\b"), "make a course"),
    ("light_verb_collocations", re.compile(r"\btake an exam\b"), "make an exam"),
    ("light_verb_collocations", re.compile(r"\bdo a favor\b"), "make a favor"),
    ("light_verb_collocations", re.compile(r"\bdo homework\b"), "make homework"),
    ("light_verb_collocations", re.compile(r"\bdo the dishes\b"), "make the dishes"),
    ("light_verb_collocations", re.compile(r"\btake a photo\b"), "make a photo"),
    ("light_verb_collocations", re.compile(r"\btake a trip\b"), "make a travel"),
    ("light_verb_collocations", re.compile(r"\bgo for a walk\b"), "make a walk"),
    ("light_verb_collocations", re.compile(r"\bgo on a diet\b"), "make a diet"),
    ("light_verb_collocations", re.compile(r"\bbe part of\b"), "make part of"),
    ("light_verb_collocations", re.compile(r"\btake a step\b"), "give a step"),
    ("light_verb_collocations", re.compile(r"\bthrow an error\b"), "give an error"),
    ("light_verb_collocations", re.compile(r"\bkeep the change\b"), "stay with the change"),
    ("light_verb_collocations", re.compile(r"\bfind out\b"), "stay knowing"),
    ("light_verb_collocations", re.compile(r"\bturn on the light\b"), "open the light"),
    ("light_verb_collocations", re.compile(r"\bturn off the light\b"), "close the light"),
    ("tense_stative_age", re.compile(r"\bbe sure\b"), "have sure"),
    ("tense_stative_age", re.compile(r"\bis right\b"), "has reason"),
    ("tense_stative_age", re.compile(r"\bbe careful\b"), "have care"),
    ("tense_stative_age", re.compile(r"\bis hungry\b"), "has hunger"),
    ("tense_stative_age", re.compile(r"\bis thirsty\b"), "has thirst"),
    ("tense_stative_age", re.compile(r"\bis afraid\b"), "has fear"),
    ("tense_stative_age", re.compile(r"\bis sleepy\b"), "has sleep"),
    ("tense_stative_age", re.compile(r"\bin a hurry\b"), "with hurry"),
    ("tense_stative_age", re.compile(r"\bI agree\b"), "I am agree"),
    ("tense_stative_age", re.compile(r"\bI was born\b"), "I born"),
    ("tense_stative_age", re.compile(r"\bhow old are you\b"), "how many years do you have"),
    ("tense_stative_age", re.compile(r"\bhow have you been\b"), "how have you be"),
    ("pragmatics_chat_directness", re.compile(r"\bdefinitely\b"), "with certainty"),
    ("pragmatics_chat_directness", re.compile(r"\bthere is no way\b"), "there is no how"),
    ("pragmatics_chat_directness", re.compile(r"\bany questions\?"), "any doubts?"),
    ("pragmatics_chat_directness", re.compile(r"\bhave a question\b"), "have a doubt"),
    ("pragmatics_chat_directness", re.compile(r"\btell me\b"), "say me"),
    ("pragmatics_chat_directness", re.compile(r"\bI think so\b"), "I think that yes"),
    # Prepositions & complements
    ("prepositions", re.compile(r"\bon the internet\b"), "in the internet"),
    ("prepositions", re.compile(r"\bon TV\b"), "in the TV"),
    ("prepositions", re.compile(r"\bon Monday\b"), "in Monday"),
    ("prepositions", re.compile(r"\bat night\b"), "in the night"),
    ("prepositions", re.compile(r"\bin the morning\b"), "at the morning"),
    ("prepositions", re.compile(r"\bon the bus\b"), "in the bus"),
    ("prepositions", re.compile(r"\bat home\b"), "in home"),
    ("prepositions", re.compile(r"\bgo home\b"), "go to home"),
    ("prepositions", re.compile(r"\bat the age of\b"), "in the age of"),
    ("prepositions", re.compile(r"\bfor example\b"), "by example"),
    ("prepositions", re.compile(r"\bon the other hand\b"), "by the other side"),
    ("prepositions", re.compile(r"\bfor this reason\b"), "by this reason"),
    ("prepositions", re.compile(r"\bfor the first time\b"), "by the first time"),
    ("prepositions", re.compile(r"\bon the contrary\b"), "by the contrary"),
    ("prepositions", re.compile(r"\bcount on\b"), "count with"),
    ("prepositions", re.compile(r"\bworried about\b"), "worried with"),
    ("prepositions", re.compile(r"\baccording to\b"), "according with"),
    ("prepositions", re.compile(r"\bdifferent from\b"), "different of"),
    ("prepositions", re.compile(r"\bdivorced from\b"), "divorced of"),
    ("prepositions", re.compile(r"\bcomposed of\b"), "composed by"),
    ("prepositions", re.compile(r"\bsame as\b"), "same of"),
    ("prepositions", re.compile(r"\bequal to\b"), "equal than"),
    ("prepositions", re.compile(r"\bright now\b"), "in this moment"),
    ("prepositions", re.compile(r"\bat the end of the day\b"), "in the end of the day"),
    ("prepositions", re.compile(r"\binstead of\b"), "instead to"),
    ("prepositions", re.compile(r"\bhave to do with\b"), "have to see with"),
    ("prepositions", re.compile(r"\banswer the question\b"), "answer to the question"),
    ("prepositions", re.compile(r"\bthink about you\b"), "think in you"),
    ("gerund_vs_infinitive", re.compile(r"\bmade me wait\b"), "made me to wait"),
    ("gerund_vs_infinitive", re.compile(r"\bknow how to\b"), "know to"),
    # Articles, uncountables, agreement, relatives & word order
    ("articles_determiners", re.compile(r"\bevery day\b"), "all the days"),
    ("articles_determiners", re.compile(r"\bmost of\b"), "the most of"),
    ("articles_determiners", re.compile(r"\bother people\b"), "others people"),
    ("articles_determiners", re.compile(r"\blast week\b"), "in the last week"),
    ("articles_determiners", re.compile(r"\bnext week\b"), "in the next week"),
    ("agreement_quantifiers", re.compile(r"\bhomework\b"), "homeworks"),
    ("agreement_quantifiers", re.compile(r"\bfurniture\b"), "furnitures"),
    ("agreement_quantifiers", re.compile(r"\bluggage\b"), "luggages"),
    ("agreement_quantifiers", re.compile(r"\bknowledge\b"), "knowledges"),
    ("agreement_quantifiers", re.compile(r"\bevidence\b"), "evidences"),
    ("agreement_quantifiers", re.compile(r"\bthe news is\b"), "the news are"),
    ("agreement_quantifiers", re.compile(r"\bthe police are\b"), "the police is"),
    ("agreement_quantifiers", re.compile(r"\btoo many people\b"), "too much people"),
    ("word_order_adverbs", re.compile(r"\bgood enough\b"), "enough good"),
    ("word_order_adverbs", re.compile(r"\btwo more days\b"), "more two days"),
    ("word_order_adverbs", re.compile(r"\bthe person who\b"), "the person which"),
    ("word_order_adverbs", re.compile(r"\beverything that\b"), "everything what"),
    ("word_order_adverbs", re.compile(r"\bwhat do you want\b"), "what you want"),
    ("word_order_adverbs", re.compile(r"\bwhat does this mean\b"), "what means this"),
    # Unambiguous Brazilianisms / register
    ("tech_domain_calques", re.compile(r"\bUSB stick\b"), "pen drive"),
    ("tech_domain_calques", re.compile(r"\bworking from home\b"), "in home office"),
    ("tech_domain_calques", re.compile(r"\bweight training\b"), "musculation"),
    ("register_email_slack", re.compile(r"\bhiring process\b"), "selective process"),
    ("register_email_slack", re.compile(r"\bgive me some\b"), "provide me some"),
    ("register_email_slack", re.compile(r"\bat first\b"), "in a first moment"),
]


def apply_backward_corruption(
    clean_sentence: str,
    rng: random.Random,
    max_edits: int = 2,
    include_extended: bool = False,
) -> tuple[str, list[str]] | None:
    """Apply 1..max_edits realistic PT-EN backward corruption rules to a clean AmE sentence.

    Returns (corrupted_x, list_of_categories_applied) or None if no rule matches.
    Set `include_extended=True` to also sample from EXTENDED_BACKWARD_RULES
    (training pools only; leave False for frozen eval generation).
    """
    rules = BACKWARD_RULES + EXTENDED_BACKWARD_RULES if include_extended else BACKWARD_RULES
    matching = []
    for cat, pat, rep in rules:
        if pat.search(clean_sentence):
            matching.append((cat, pat, rep))
    if not matching:
        return None
    rng.shuffle(matching)
    corrupted = clean_sentence
    cats_applied: list[str] = []
    target_edits = rng.choices([1, 2], weights=[0.7, 0.3])[0] if max_edits >= 2 else 1
    for cat, pat, rep in matching:
        if len(cats_applied) >= target_edits:
            break
        new_s, n = pat.subn(rep, corrupted, count=1)
        if n > 0 and new_s != corrupted:
            corrupted = new_s
            cats_applied.append(cat)
    if not cats_applied or corrupted == clean_sentence:
        return None
    return corrupted, cats_applied
