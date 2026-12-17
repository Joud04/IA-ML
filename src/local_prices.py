"""Médiane des annonces proches, calculée uniquement sur les données autorisées."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold


def location_groups(frame):
    # Comparer des locations de même type et de capacité proche.
    size = pd.cut(frame.accommodates, [-np.inf, 2, 4, np.inf], labels=False)
    return frame.groupby(["city", "room_type", size], observed=True).indices


def coordinates(frame):
    # Conversion approximative en km pour ces quatre territoires français.
    return frame[["latitude", "longitude"]].to_numpy(float) * [111, 77]


class NearbyMedian(TransformerMixin, BaseEstimator):
    """Le modèle reçoit le logarithme du prix. La médiane locale a la même échelle."""

    def __init__(self, neighbors=30):
        self.neighbors = neighbors

    def fit(self, X, y):
        if self.neighbors < 2:
            raise ValueError("Il faut au moins deux voisins.")
        self.references_ = {}
        coords = coordinates(X)
        for key, rows in location_groups(X).items():
            valid = rows[np.isfinite(coords[rows]).all(axis=1)]
            if len(valid) >= 5:
                self.references_[key] = cKDTree(coords[valid]), np.asarray(y)[valid]
        return self

    def transform(self, X):
        values = np.full(len(X), np.nan)
        coords = coordinates(X)
        for key, rows in location_groups(X).items():
            if key not in self.references_:
                continue
            tree, prices = self.references_[key]
            valid = rows[np.isfinite(coords[rows]).all(axis=1)]
            _, idx = tree.query(coords[valid], k=min(self.neighbors, len(prices)))
            values[valid] = np.median(prices[idx], axis=1)
        return X.assign(local_median=values)

    def fit_transform(self, X, y, hosts=None):
        # Chaque annonce est comparée à des hôtes des quatre autres groupes.
        if hosts is None or pd.isna(hosts).any():
            raise ValueError("Identifiants des hôtes requis pour les prix locaux.")
        values = np.full(len(X), np.nan)
        for ref, query in GroupKFold(5).split(X, groups=hosts):
            self.fit(X.iloc[ref], np.asarray(y)[ref])
            values[query] = self.transform(X.iloc[query]).local_median
        # Pour les futures prédictions, toutes les références d'apprentissage sont admises.
        self.fit(X, y)
        return X.assign(local_median=values)
