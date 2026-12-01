"""The 10 target clause categories (names from CUAD) with plain-English definitions.

The definitions are paraphrased from the CUAD category descriptions and are
inserted into prompts, so the model and the evaluation use the same meaning.
"""

from __future__ import annotations

from enum import Enum


class Category(str, Enum):
    GOVERNING_LAW = "Governing Law"
    EXPIRATION_DATE = "Expiration Date"
    RENEWAL_TERM = "Renewal Term"
    NOTICE_PERIOD_TO_TERMINATE_RENEWAL = "Notice Period to Terminate Renewal"
    TERMINATION_FOR_CONVENIENCE = "Termination for Convenience"
    CHANGE_OF_CONTROL = "Change of Control"
    ANTI_ASSIGNMENT = "Anti-Assignment"
    NON_COMPETE = "Non-Compete"
    CAP_ON_LIABILITY = "Cap on Liability"
    UNCAPPED_LIABILITY = "Uncapped Liability"


DEFINITIONS: dict[Category, str] = {
    Category.GOVERNING_LAW: "Which state's or country's law governs the interpretation of the contract.",
    Category.EXPIRATION_DATE: "On what date the contract's initial term expires, or how that date is determined.",
    Category.RENEWAL_TERM: "What the renewal term is after the initial term expires, including automatic extensions and unilateral extensions with advance notice.",
    Category.NOTICE_PERIOD_TO_TERMINATE_RENEWAL: "The notice period required to terminate renewal (e.g. notice must be given 90 days before the end of the term).",
    Category.TERMINATION_FOR_CONVENIENCE: "Whether a party can terminate the contract without cause, solely by giving notice and/or paying a fee.",
    Category.CHANGE_OF_CONTROL: "Whether one party has a right (e.g. to terminate or to consent) when the other party undergoes a change of control, such as a merger, stock sale, or sale of substantially all assets.",
    Category.ANTI_ASSIGNMENT: "Whether consent or notice of a party is required if the contract is assigned to a third party.",
    Category.NON_COMPETE: "Whether there is a restriction on a party's ability to compete with the counterparty or to operate in a certain geography, business or technology sector.",
    Category.CAP_ON_LIABILITY: "Whether the contract caps liability on breach of contract, e.g. a limit on the amount or the time to bring a claim.",
    Category.UNCAPPED_LIABILITY: "Whether a party's liability is uncapped upon breach of contract, e.g. carve-outs from a liability cap such as for indemnification, confidentiality breaches or gross negligence.",
}

DEFAULT_QUESTIONS: dict[Category, str] = {
    c: f"Does this contract contain a '{c.value}' clause? If so, what does it say?" for c in Category
}


def parse_category(value: str) -> Category:
    """Accept the exact CUAD name or a loose form like 'renewal-term' / 'cap_on_liability'."""
    norm = value.strip().lower().replace("_", " ").replace("-", " ")
    for c in Category:
        if c.value.lower().replace("-", " ") == norm or c.name.lower().replace("_", " ") == norm:
            return c
    raise ValueError(f"Unknown category {value!r}. Choose from: {', '.join(c.value for c in Category)}")
