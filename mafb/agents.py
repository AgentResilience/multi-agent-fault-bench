PROMPT_VERSION = "0.2.0"


def messages(system, user):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def planner_messages(question):
    return messages(
        "Create a short mathematical solution plan. "
        "Use at most four short numbered steps. "
        "Identify the necessary operations. "
        "Do not solve the entire problem.",
        f"Problem:\n{question}",
    )


def worker_messages(
    question,
    plan,
    previous=None,
    feedback=None,
):
    user = (
        f"Problem:\n{question}\n\n"
        f"Suggested plan:\n{plan}"
    )

    if previous is not None:
        user += (
            f"\n\nRejected solution:\n{previous}"
            f"\n\nChecker feedback:\n{feedback}"
            "\n\nRecalculate independently from "
            "the original problem."
        )

    return messages(
        "Solve the mathematics problem independently. "
        "The suggested plan may be wrong. "
        "Check all operations yourself. "
        "Show at most four short calculation lines. "
        "End with FINAL_ANSWER: followed by a number. "
        "Do not include units or text after the number.",
        user,
    )


def checker_messages(question, solution):
    return messages(
        "Check the mathematical answer independently. "
        "Use at most three short lines. "
        "On rejection, identify the specific error "
        "or provide the corrected calculation. "
        "Your final line must be exactly "
        "VERDICT: ACCEPT or VERDICT: REJECT. "
        "Do not write a long explanation.",
        f"Problem:\n{question}\n\n"
        f"Proposed solution:\n{solution}",
    )


def single_messages(question):
    return worker_messages(question, 'Solve directly from the problem.')
