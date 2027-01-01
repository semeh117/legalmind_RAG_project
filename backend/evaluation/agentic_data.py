"""Questions of the classic vs agentic comparison.

Experiment A: same source for both systems (documents only), to compare the METHODS.
Experiment B: questions that also need SQL or the web, to measure the added CAPABILITY.
Expected figures were computed directly from data/hr.db, for TODAY.
`must_contain`: patterns a correct answer has to match (exact check, without any LLM).
"""
from evaluation.golden_data import GOLDEN_DATASET

TODAY = "2026-12-30"


def _golden(start: str) -> dict:
    item = next(g for g in GOLDEN_DATASET if g["question"].startswith(start))
    return {"question": item["question"], "expected": item["expected_answer"]}


DOCS, SQL, WEB = "search_documents", "query_hr_database", "search_web"

EXPERIMENT_A = [
    {"id": "A1", "type": "lookup", **_golden("How many days of Paid Time Off"), "must_contain": [r"\b20\b"]},
    {"id": "A2", "type": "lookup", **_golden("What is the maximum duration of a telework"), "must_contain": [r"one[- ]year|1[- ]year"]},
    {"id": "A3", "type": "lookup", **_golden("How long do I have to file"), "must_contain": [r"\b180\b", r"\b300\b"]},
    {"id": "A4", "type": "calculation", **_golden("what is the total potential annual"), "must_contain": [r"155[, ]?250"]},
    {"id": "A5", "type": "calculation", **_golden("If the employee is terminated without cause after 3"), "must_contain": [r"33[, ]?750"]},
    {"id": "A6", "type": "multi-document", **_golden("The contract says the data engineer works"), "must_contain": [r"alternative|residence|home"]},
    {"id": "A7", "type": "absent", **_golden("What is the employee's non-compete"), "must_contain": []},
    {"id": "A8", "type": "absent", **_golden("What is the federal minimum wage"), "must_contain": []},
]

EXPERIMENT_B = [
    {"id": "B1", "type": "SQL", "tools": [SQL],
     "question": "What is the average salary of our current remote employees in each department?",
     "expected": "Data & Analytics $137,600; Engineering $141,333; Sales $113,500. The other departments have no remote employee.",
     "must_contain": [r"137[, ]?600", r"141[, ]?333", r"113[, ]?500"]},
    {"id": "B2", "type": "SQL", "tools": [SQL],
     "question": "Which department took the most approved sick leave days in 2026, and how many?",
     "expected": "Data & Analytics, with 10 days.", "must_contain": [r"Data (?:&|and) Analytics", r"\b10\b"]},
    {"id": "B3", "type": "SQL", "tools": [SQL],
     "question": "Who is Nadia Kowalski's manager, and what is the manager's job title?",
     "expected": "Omar Haddad, Head of Data.", "must_contain": [r"Omar Haddad", r"Head of Data"]},
    {"id": "B4", "type": "web", "tools": [WEB],
     "question": "What is the latest news from the EEOC about age discrimination?",
     "expected": "No fixed answer: one or more dated 2026 news items about the EEOC and age discrimination, each found in the evidence.",
     "must_contain": [r"2026"]},
    {"id": "B5", "type": "documents + SQL", "tools": [DOCS, SQL],
     "question": "Which Data Engineers took more PTO in 2026 than their contract allows?",
     "expected": "Only Sofia Marchetti: 23 days, while the contract allows 20.",
     "must_contain": [r"Sofia Marchetti", r"\b23\b", r"\b20\b"]},
    {"id": "B6", "type": "documents + SQL", "tools": [DOCS, SQL],
     "question": "If Marcus Webb, a Data Engineer, were terminated without cause today, how much severance would his contract give him?",
     "expected": "4 months of base salary, that is $45,000: hired on 2022-08-15, so 4 completed years, at $135,000 / 12 = $11,250 per month. A release of claims must be signed.",
     "must_contain": [r"45[, ]?000"]},
    {"id": "B7", "type": "documents + SQL", "tools": [DOCS, SQL],
     "question": "Do any Data Engineers come to the office more often than their contract requires?",
     "expected": "Yes, only Nadia Kowalski: 5 days per month, while the contract says up to 3.",
     "must_contain": [r"Nadia Kowalski", r"\b(?:5|five)\b", r"\b(?:3|three)\b"]},
    {"id": "B8", "type": "SQL + web", "tools": [SQL, WEB],
     "question": "How does the average salary of our current Data Engineers compare with the US market?",
     "expected": "The internal average is $136,500 (4 active Data Engineers). It is compared with a US market figure found on the web, with its source.",
     "must_contain": [r"136[, ]?500"]},
    {"id": "B9", "type": "documents + web", "tools": [DOCS, WEB],
     "question": "Our EEOC document gives a deadline to file a discrimination charge. Does the current information on the web say the same?",
     "expected": "The document says 180 or 300 days depending on where you live or work. The web confirms it: 180 days, extended to 300 days when a state or local agency enforces a similar law.",
     "must_contain": [r"\b180\b", r"\b300\b"]},
    {"id": "B10", "type": "all three", "tools": [DOCS, SQL, WEB],
     "question": "How many of our current employees are 40 or older, what protects them against discrimination according to our documents, and is there recent news about it?",
     "expected": "11 employees. The EEOC document says that age discrimination (40 and older) is illegal. Plus at least one recent dated news item found on the web.",
     "must_contain": [r"\b(?:11|eleven)\b", r"\b40\b"]},
]
