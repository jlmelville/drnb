import abc
from dataclasses import dataclass, field

import numpy as np

from drnb.embed import get_coords
from drnb.embed.context import EmbedContext
from drnb.eval.display import evaluation_table
from drnb.log import log
from drnb.types import EmbeddingInput


@dataclass
class EvalResult:
    """Result of an embedding evaluation.

    Attributes:
    eval_type: str - type of evaluation (e.g. "RTE")
    label: str - label for the evaluation (e.g. "RandomTripletEval")
    value: float - evaluation result
    info: dict - additional information about the evaluation
    """

    eval_type: str = ""
    label: str = ""
    value: float = 0.0
    info: dict = field(default_factory=dict)

    def _repr_html_(self) -> str:
        return evaluation_table([self])

    def compact(self):
        """Show this score in the single-row notebook layout."""
        return EvalResults([self]).compact()


class EvalResults(list[EvalResult]):
    """Ordered scores with grouped notebook output. Use scores.compact() for one row."""

    def _repr_html_(self) -> str:
        return evaluation_table(self)

    def compact(self):
        """Return a single-row notebook view without changing the scores."""
        from IPython.display import HTML

        return HTML(evaluation_table(self, compact=True))


class EmbeddingEval(abc.ABC):
    """Base class for embedding evaluators. Subclasses must implement the evaluate
    method and may optionally implement the requires method.

    The evaluate method returns one EvalResult or a list of results."""

    def requires(self) -> dict:
        """Return a dictionary of requirements for this evaluator. Used when exporting
        an embedding to ensure that all necessary data is present."""
        return {}

    @abc.abstractmethod
    def evaluate(
        self, X: np.ndarray, coords: np.ndarray, ctx: EmbedContext | None = None
    ) -> EvalResult | list[EvalResult]:
        """Return one or more results for the embedding."""
        raise NotImplementedError


def evaluate_embedding(
    evaluators: list[EmbeddingEval],
    X: np.ndarray,
    embedding: EmbeddingInput,
    ctx: EmbedContext | None = None,
) -> EvalResults:
    """Evaluate an embedding and collect scores in evaluator order."""

    coords = get_coords(embedding)
    if ctx is not None and ctx.diagnostics_for(X, coords) is None:
        ctx = ctx.for_diagnostics(X, coords)

    eval_results = EvalResults()
    for evaluator in evaluators:
        log.info(evaluator)
        eval_result = evaluator.evaluate(X, coords, ctx=ctx)
        if isinstance(eval_result, (list, tuple)):
            eval_results += eval_result
        else:
            eval_results.append(eval_result)
    return eval_results
