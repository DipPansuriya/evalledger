from evalledger.models import AccountingState
from evalledger.serialization import JSONValue


def binary_state(
    score: JSONValue, *, inspect_labels: bool = False, failed: bool = False
) -> AccountingState:
    if isinstance(score, (int, float)):
        if score == 1:
            return AccountingState.SCORED_CORRECT
        if score == 0:
            return AccountingState.SCORED_INCORRECT
    if inspect_labels and isinstance(score, str):
        if score == "C":
            return AccountingState.SCORED_CORRECT
        if score == "I":
            return AccountingState.SCORED_INCORRECT
    return AccountingState.FAILED if failed else AccountingState.UNSCORED
