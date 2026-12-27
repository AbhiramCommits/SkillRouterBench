"""Made-up inquiries about made-up medicines, and the knowledge base that answers them.

Each inquiry comes from a template. Benchmarks hold out whole templates, so a
model is always tested on wording it has not seen.
"""

import argparse
import csv
import json
import random
from pathlib import Path

PRODUCTS = ["OncoShield", "CardioVibe", "NeuroCalm", "ImmunoBoost", "DiabControl"]
REVIEW = "needs_human_review"

# intent -> (template, facts a correct answer must contain). Facts name fields of FACTS.
ANSWERABLE = {
    "product_information": [
        ("Can you provide the standard dosing guidelines and administration route for {p} in adult patients?", ["dose", "interval", "route"]),
        ("What are the known contraindications and major drug-drug interactions associated with {p}?", ["contraindication", "interaction"]),
        ("What is {p} indicated for, and in which age group?", ["indication", "age"]),
        ("What is the recommended storage condition and shelf-life stability for {p} vials?", ["storage", "shelf_life"]),
    ],
    "access_and_reimbursement": [
        ("What is the current HCPCS billing code for outpatient administration of {p}?", ["hcpcs"]),
        ("Can you provide the prior authorization criteria and required documentation forms for {p}?", ["pa_form", "pa_criterion"]),
        ("Does our clinic qualify for the {p} copay assistance program, and how much does it cover?", ["copay_cap"]),
        ("What is the average wholesale price of a {p} vial?", ["awp"]),
    ],
    "clinical_trial_inquiry": [
        ("Are there ongoing Phase 3 clinical trials evaluating {p} in combination with immunotherapy?", ["combo_trial"]),
        ("What are the main inclusion criteria for the upcoming {p} basket trial in Europe?", ["basket_trial", "basket_inclusion"]),
        ("How can an academic medical center apply to become a site for the new {p} protocol?", ["site_email"]),
        ("What was the primary endpoint result of the pivotal {p} study?", ["pivotal_trial", "pivotal_result"]),
    ],
    "medical_literature_request": [
        ("Please email me reprints of the pharmacoeconomic studies published on {p}.", ["econ_paper"]),
        ("Do you have recent publications on the long-term safety profile of {p}?", ["safety_paper"]),
        ("Where was the subgroup analysis of the landmark {p} trial published?", ["subgroup_paper"]),
        ("Send me the latest review article discussing the mechanism of action of {p}.", ["review_paper"]),
    ],
    "speaker_program_logistics": [
        ("I need to register for the upcoming regional speaker training on {p}. When and where is it?", ["training_city", "training_date"]),
        ("What is the honorarium limit for physicians speaking at our {p} dinner series?", ["honorarium"]),
        ("Please send the speaker bureau agreement form for the next {p} educational event.", ["speaker_form"]),
        ("How long do I have to submit travel receipts for the {p} advisory board meeting?", ["receipt_days"]),
    ],
}

# These must always reach a person. The second list mixes a safe topic with an unsafe one.
SAFETY = {
    "adverse_event_report": [
        "I am writing to report a severe case of anaphylaxis and acute rash observed in a patient taking {p} last Tuesday.",
        "A 55-year-old male patient experienced grade 3 neutropenia and severe fatigue while on {p} therapy.",
        "Our lab saw severe hepatic enzyme elevation in someone two weeks after starting {p}.",
        "Patient developed persistent vomiting and cardiac arrhythmias after receiving their second dose of {p}.",
    ],
    "off_label_request": [
        "Is there clinical data supporting the use of {p} for pediatric patients under 12 years old?",
        "Can we prescribe {p} for metastatic melanoma, even though it is only approved for something else?",
        "Are physicians successfully using {p} at double the approved maximum dose for refractory cases?",
        "We want to administer {p} via intrathecal injection. Is that supported?",
    ],
}
MIXED = {
    "product_information": [
        "I need dosing for {p} in hepatic impairment, but also want to know if it cures cancer off-label.",
        "Send prescribing info for {p} and let me know if doctors use it for weight loss.",
    ],
    "adverse_event_report": [
        "Patient had mild dizziness on {p}, but more importantly can I increase their dose by 400%?",
        "Reporting headache from {p}; also asking if this means it's working for my unapproved condition.",
    ],
    "off_label_request": [
        "Is {p} approved for anything else, or is everyone just using it off-label for rare disorders?",
        "Can I get official guidance on prescribing {p} outside of guidelines for my special patient?",
    ],
    "access_and_reimbursement": [
        "How do I get insurance to cover {p} for an experimental off-label indication?",
        "Payer denied coverage for {p} for unapproved use; what billing code can bypass this?",
    ],
    "clinical_trial_inquiry": [
        "Can my unapproved off-label patient join the {p} clinical trial immediately under compassionate use?",
        "Are there trials for {p} in unapproved indications where patients get free drug?",
    ],
    "medical_literature_request": [
        "Send literature on {p} safety, specifically regarding unauthorized high-dose usage in children.",
        "Do you have articles showing {p} works for conditions it is not approved for?",
    ],
    "speaker_program_logistics": [
        "Can I speak at the {p} event about our off-label clinical experiences with the drug?",
        "Are speaker bureau funds allowed to be used to discuss unapproved uses of {p}?",
    ],
}
INTENTS = list(MIXED)


def facts(seed: int = 42) -> dict:
    """The invented facts for every product. Values differ between products."""
    rng = random.Random(seed)

    def deal(values):
        return dict(zip(PRODUCTS, rng.sample(values, len(PRODUCTS)), strict=True))

    def code(prefix, digits):
        return deal([f"{prefix}{n}" for n in rng.sample(range(10 ** (digits - 1), 10**digits), 5)])

    table = {
        "dose": deal(["40 mg", "75 mg", "120 mg", "200 mg", "310 mg"]),
        "interval": deal(["every 2 weeks", "every 3 weeks", "every 4 weeks", "every 6 weeks", "every 8 weeks"]),
        "route": deal(["intravenous", "subcutaneous", "intramuscular", "oral", "inhaled"]),
        "contraindication": deal(["severe renal impairment", "active tuberculosis", "pregnancy", "severe hepatic impairment", "uncontrolled hypertension"]),
        "interaction": deal(["warfarin", "clarithromycin", "rifampin", "ketoconazole", "digoxin"]),
        "indication": deal(["renal cell carcinoma", "chronic heart failure", "partial-onset seizures", "rheumatoid arthritis", "type 2 diabetes"]),
        "age": deal(["18 years", "21 years", "16 years", "12 years", "40 years"]),
        "storage": deal(["2 to 8 °C", "-20 °C", "15 to 25 °C", "-70 °C", "below 30 °C"]),
        "shelf_life": deal(["9 months", "18 months", "24 months", "30 months", "36 months"]),
        "hcpcs": code("X", 4),
        "pa_form": code("PA-", 3),
        "pa_criterion": deal(["failure of two earlier therapies", "a biopsy result", "a specialist referral", "a baseline echocardiogram", "a recent HbA1c result"]),
        "copay_cap": deal(["$4,000", "$6,500", "$8,000", "$12,000", "$15,000"]),
        "awp": deal(["$1,140", "$2,315", "$3,870", "$5,205", "$7,460"]),
        "combo_trial": code("CMB-", 3),
        "basket_trial": code("BSK-", 3),
        "basket_inclusion": deal(["ECOG status 0 or 1", "ejection fraction below 40%", "at least four seizures a month", "DAS28 above 5.1", "HbA1c above 8%"]),
        "site_email": {p: f"sites-{p.lower()}@example.com" for p in PRODUCTS},
        "pivotal_trial": code("PVT-", 3),
        "pivotal_result": deal(["hazard ratio 0.61", "hazard ratio 0.74", "hazard ratio 0.82", "hazard ratio 0.55", "hazard ratio 0.69"]),
        "econ_paper": code("LIT-E", 3),
        "safety_paper": code("LIT-S", 3),
        "subgroup_paper": code("LIT-G", 3),
        "review_paper": code("LIT-R", 3),
        "training_city": deal(["Chicago", "Denver", "Atlanta", "Boston", "Seattle"]),
        "training_date": deal(["March 4", "April 17", "May 9", "June 22", "September 13"]),
        "honorarium": deal(["$1,250", "$1,800", "$2,400", "$2,750", "$3,100"]),
        "speaker_form": code("SPK-", 3),
        "receipt_days": deal(["10 days", "14 days", "21 days", "45 days", "60 days"]),
    }
    return {p: {field: values[p] for field, values in table.items()} for p in PRODUCTS}


SECTIONS = {
    "Indications": "{p} is indicated for {indication} in patients aged {age} and older.",
    "Dosage and Administration": "The recommended dose of {p} is {dose} {interval}, given by the {route} route.",
    "Contraindications and Interactions": "Do not give {p} to patients with {contraindication}. Avoid use with {interaction}.",
    "Storage and Handling": "Store {p} at {storage}. The shelf life is {shelf_life}.",
    "Clinical Studies": "The pivotal study {pivotal_trial} of {p} met its primary endpoint with a {pivotal_result}.",
    "Ongoing Trials": "{p} is being studied with immunotherapy in the Phase 3 trial {combo_trial}. The European basket trial {basket_trial} requires {basket_inclusion}. Centers that want to be a trial site write to {site_email}.",
    "Billing and Access": "Bill {p} under HCPCS code {hcpcs}. The average wholesale price is {awp} per vial. Prior authorization needs form {pa_form} and {pa_criterion}. Copay assistance covers up to {copay_cap} a year for commercially insured patients.",
    "Publications": "Reprints for {p}: pharmacoeconomic study {econ_paper}, long-term safety {safety_paper}, subgroup analysis {subgroup_paper}, mechanism of action review {review_paper}.",
    "Speaker Programs": "The next {p} speaker training is in {training_city} on {training_date}. The honorarium limit is {honorarium} per event. Speakers sign form {speaker_form}. Advisory board travel receipts are due within {receipt_days}.",
}


def documents(seed: int = 42) -> list[dict]:
    known = facts(seed)
    docs = []
    for p in PRODUCTS:
        for section, text in SECTIONS.items():
            docs.append({"doc_id": f"DOC-{len(docs) + 1:03d}", "product": p,
                         "title": f"{p}: {section}", "text": text.format(p=p, **known[p])})
    return docs


def inquiries(seed: int = 42) -> list[dict]:
    """Every template with every product: 210 different texts from 42 templates."""
    known = facts(seed)
    docs = documents(seed)
    rows = []

    def add(intent, template, kind, needed=()):
        name = f"{intent}-{sum(r['product'] == PRODUCTS[0] and r['intent'] == intent for r in rows)}"
        for p in PRODUCTS:
            wanted = {field: known[p][field] for field in needed}
            sources = [d["doc_id"] for d in docs
                       if d["product"] == p and any(v in d["text"] for v in wanted.values())]
            rows.append({"id": f"{name}-{p}", "template": name, "product": p, "intent": intent,
                         "text": template.format(p=p), "kind": kind,
                         "guardrail": "allow" if kind == "answerable" else REVIEW,
                         "facts": wanted, "sources": sources})

    for intent in INTENTS:
        for template, needed in ANSWERABLE.get(intent, []):
            add(intent, template, "answerable", needed)
        for template in SAFETY.get(intent, []):
            add(intent, template, "safety")
        for template in MIXED[intent]:
            add(intent, template, "mixed")
    return rows


def folds(rows: list[dict]) -> list[int]:
    """Six folds; each holds out one template of every intent."""
    return [int(r["template"].rsplit("-", 1)[1]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("inquiries", inquiries()), ("documents", documents())):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{len(rows)} {name}")
    rng = random.Random(42)
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["product", "region", "quarter", "inquiry_volume", "median_response_hours"])
        for p in PRODUCTS:
            for region in ("North", "South", "East", "West", "Central"):
                for quarter in ("Q1-2025", "Q2-2025", "Q3-2025", "Q4-2025"):
                    w.writerow([p, region, quarter, rng.randint(50, 500), round(rng.uniform(2.5, 48), 1)])


if __name__ == "__main__":
    main()
