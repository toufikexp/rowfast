"""Compile fitted scikit-learn pipelines into native single-row predictors."""

from ._predictor import Predictor, UnsupportedStepError, load

__version__ = "0.1.0.dev0"

__all__ = ["Predictor", "UnsupportedStepError", "compile", "load"]


def compile(pipeline, check=None):
    """Compile a fitted scikit-learn pipeline or estimator.

    Parameters
    ----------
    pipeline : fitted Pipeline, ColumnTransformer or estimator
    check : data frame, array or list of documents, optional
        Sample input. When given, the compiled predictor is compared with
        scikit-learn on every row of it, one row at a time, and a
        ``RuntimeError`` is raised on any difference.

    Returns
    -------
    Predictor

    Raises
    ------
    UnsupportedStepError
        If a step or one of its options has no exact native equivalent here.
    """
    from ._compile import compile_pipeline

    return compile_pipeline(pipeline, check)
