"""Fit the optional non-commercial CatMeows classifiers from the verified archive."""

import io
import tempfile
import wave
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from lynx.voters import CONTEXTS, Encoders, mono8
from scripts.fetch_models import MODELS


def fit(yam, perch, acoustic, y):
    """Fixed validation recipes. Export numeric arrays for NumPy-only inference."""
    weights = {"classes": CONTEXTS}
    for key, features in (("yam", yam), ("perch", perch)):
        gram = features @ features.T
        coef = np.zeros((len(y), 3))
        bias = np.zeros(3)
        for i in range(3):
            model = SVC(C=4, kernel="precomputed", class_weight="balanced")
            model.fit(gram, y == i)
            coef[model.support_, i] = model.dual_coef_[0]
            bias[i] = model.intercept_[0]
        weights[key + "_coef"] = features.T @ coef
        weights[key + "_bias"] = bias

    forest = ExtraTreesClassifier(
        n_estimators=128,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=217,
        n_jobs=1,
    ).fit(acoustic, y)
    # Combine the trees in one flat array, retaining the root of each tree.
    attrs = defaultdict(list)
    offset = 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        attrs["roots"].append(offset)
        for key, child in (
            ("left", tree.children_left),
            ("right", tree.children_right),
        ):
            attrs[key].extend(np.where(child < 0, -1, child + offset))
        attrs["feature"].extend(tree.feature)
        attrs["cut"].extend(tree.threshold)
        values = tree.value[:, 0]
        attrs["leaf"].extend(values / values.sum(1, keepdims=True))
        offset += tree.node_count
    return {**weights, **attrs}


def examples(models):
    encoder = Encoders(models)
    with zipfile.ZipFile(models / "catmeows.zip") as archive:
        files = sorted(name for name in archive.namelist() if name.endswith(".wav"))
        if len(files) != 440:
            raise ValueError("Expected the 440 isolated CatMeows calls")
        for i, name in enumerate(files):
            if i % 50 == 0:
                print(f"Preparing local voting models · {i}/{len(files)}", flush=True)
            with wave.open(io.BytesIO(archive.read(name))) as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
                    8000,
                    1,
                    2,
                ):
                    raise ValueError("Unexpected CatMeows format")
                x = np.frombuffer(wav.readframes(wav.getnframes()), "<i2") / 32768.0
            yield *encoder.encode(mono8(x, 8000)), "BFI".index(Path(name).name[0])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        weights = fit(*(np.stack(column) for column in zip(*examples(MODELS))))
    with tempfile.TemporaryDirectory(dir=MODELS) as folder:
        path = Path(folder) / "voters-v1.npz"
        np.savez_compressed(path, **weights)
        path.replace(MODELS / path.name)
