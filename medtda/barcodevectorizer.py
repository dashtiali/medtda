"""
Scikit-learn compatible barcode vectorization module for MedTDA.

This module provides the BarcodeVectorizer class, which wraps the
vectorization step of FeatureExtractor as a scikit-learn transformer.
"""

import numpy as np
from typing import Union, Optional, List, Dict, Any, Sequence
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .featureextractor import FeatureExtractor


class BarcodeVectorizer(BaseEstimator, TransformerMixin):
    """
    Vectorize persistence barcodes as a scikit-learn transformer.

    Persistent homology itself has no fitted parameters, so barcodes can be
    computed once for all images (e.g., with BarcodeExtractor). The
    vectorization step does have fitted parameters for some methods
    (dataset-level ranges for grid-based methods, learned models for
    'Atol', 'TemplateFunction' and 'AdaptiveTemplate'). Placing this
    transformer inside a scikit-learn Pipeline ensures these are fitted on
    the training fold only, so no test information leaks into the features.

    Parameters
    ----------
    vectorization_method : str or list, default='PersStats'
        Single method name or list of method names to apply.
        Same options as FeatureExtractor.
    vectorization_params : dict or None, default=None
        Method-specific parameters as {method_name: {param: value}}.
        Parameters given here (e.g., a fixed 'sample_range') are kept and
        not replaced by fitted values.
    random_state : int, default=1
        Random seed used by stochastic vectorization methods ('Atol',
        'AdaptiveTemplate') when fitting.

    Attributes
    ----------
    extractor_ : FeatureExtractor
        Fitted FeatureExtractor used for vectorization.
    feature_names_out_ : numpy.ndarray of str
        Output feature names, following MedTDA naming conventions.
    n_features_out_ : int
        Number of output features.

    Examples
    --------
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.linear_model import LogisticRegression
    >>> from medtda import BarcodeExtractor, BarcodeVectorizer
    >>> barcode_extractor = BarcodeExtractor(normalize=True)
    >>> X = [barcode_extractor.execute(img, msk) for img, msk in zip(images, masks)]
    >>> model = make_pipeline(
    ...     BarcodeVectorizer(vectorization_method=['PersStats', 'BettiCurve']),
    ...     LogisticRegression()
    ... )
    >>> model.fit(X_train, y_train)
    """

    def __init__(
        self,
        vectorization_method: Union[str, List[str]] = 'PersStats',
        vectorization_params: Optional[Dict[str, Dict[str, Any]]] = None,
        random_state: int = 1
    ):
        """Initialize BarcodeVectorizer with parameters."""
        self.vectorization_method = vectorization_method
        self.vectorization_params = vectorization_params
        self.random_state = random_state

    def _build_extractor(self) -> FeatureExtractor:
        """Create a FeatureExtractor with the user-provided parameters."""
        extractor = FeatureExtractor(
            vectorization_method=self.vectorization_method,
            random_state=self.random_state
        )
        for method, params in (self.vectorization_params or {}).items():
            extractor.set_vectorization_params(method, **params)
        return extractor

    def fit(
        self,
        X: Sequence[Dict[str, np.ndarray]],
        y: Optional[Any] = None
    ) -> "BarcodeVectorizer":
        """
        Fit vectorization ranges and learned models on training barcodes.

        Parameters
        ----------
        X : sequence of dict
            Barcode dictionaries (e.g., returned by BarcodeExtractor.execute),
            mapping dimension keys (e.g., 'H0', 'H1') to (n_features, 2) arrays.
        y : ignored
            Not used, present for scikit-learn API consistency.

        Returns
        -------
        self : BarcodeVectorizer
            Fitted vectorizer.
        """
        X = list(X)
        if len(X) == 0:
            raise ValueError("Cannot fit BarcodeVectorizer on an empty sequence of barcodes.")

        extractor = self._build_extractor()
        if any(np.size(bc) > 0 for barcodes in X for bc in barcodes.values()):
            extractor.fit_barcodes(X)

        # User-provided parameters take precedence over fitted values
        for method, params in (self.vectorization_params or {}).items():
            extractor.set_vectorization_params(method, **params)

        self.extractor_ = extractor
        self.feature_names_out_ = np.asarray(
            list(extractor.vectorize_barcodes(X[0]).keys()), dtype=object
        )
        self.n_features_out_ = len(self.feature_names_out_)
        return self

    def transform(self, X: Sequence[Dict[str, np.ndarray]]) -> np.ndarray:
        """
        Vectorize barcodes using the fitted ranges and models.

        Parameters
        ----------
        X : sequence of dict
            Barcode dictionaries mapping dimension keys to (n_features, 2) arrays.

        Returns
        -------
        numpy.ndarray
            Feature matrix of shape (n_samples, n_features_out_).
        """
        check_is_fitted(self, 'extractor_')

        rows = []
        for idx, barcodes in enumerate(X):
            features = self.extractor_.vectorize_barcodes(barcodes)
            if len(features) != self.n_features_out_ or any(
                name not in features for name in self.feature_names_out_
            ):
                raise ValueError(
                    f"Barcodes at index {idx} produce different features than the "
                    f"fitted barcodes (dimension keys: {list(barcodes.keys())}). "
                    "All barcodes must have the same homology dimensions."
                )
            rows.append([features[name] for name in self.feature_names_out_])

        return np.asarray(rows, dtype=np.float64).reshape(-1, self.n_features_out_)

    def get_feature_names_out(self, input_features: Optional[Any] = None) -> np.ndarray:
        """
        Get output feature names.

        Parameters
        ----------
        input_features : ignored
            Not used, present for scikit-learn API consistency.

        Returns
        -------
        numpy.ndarray of str
            Output feature names.
        """
        check_is_fitted(self, 'extractor_')
        return self.feature_names_out_.copy()
