import numpy as np

from experiments.personalized_ingestion.models import (
    DTWKNNClassifier,
    build_feature_matrix,
    categorical_dtw_distance,
)


def test_dtw_identity_and_symmetry():
    first = ["G5", "G1", "G2", "G3"]
    second = ["G5", "G1", "G1", "G2", "G3"]
    assert categorical_dtw_distance(first, first) == 0.0
    assert np.isclose(
        categorical_dtw_distance(first, second),
        categorical_dtw_distance(second, first),
    )


def test_feature_matrix_has_fixed_width():
    matrix, names = build_feature_matrix([["G1"], ["G5", "G1", "G3"]])
    assert matrix.shape == (2, len(names))
    assert np.isfinite(matrix).all()


def test_dtw_classifier_predicts_nearest_pattern():
    model = DTWKNNClassifier(n_neighbors=1).fit(
        [["G1", "G2"], ["G1", "G2", "G3"]], [0, 1]
    )
    assert model.predict([["G1", "G2", "G3"]]).tolist() == [1]

