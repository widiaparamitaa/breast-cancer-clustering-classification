import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

FEATURES = ['radius_mean','texture_mean','perimeter_mean','area_mean','smoothness_mean',
            'compactness_mean','concavity_mean','concave points_mean']

def load():
    return pd.read_csv('data/dataset.csv')

def split(df):
    return train_test_split(df[FEATURES], df.diagnosis.map({'B':0,'M':1}), test_size=0.2,
                            stratify=df.diagnosis, random_state=42)

def kmeans(X_train, k):
    sc = StandardScaler().fit(X_train); S = sc.transform(X_train)
    return KMeans(k, n_init=10, random_state=42).fit(S), sc, S

class ClusterFeature(KMeans):
    def transform(self, X): return np.column_stack([X, self.predict(X)])
    def fit_transform(self, X, y=None, sample_weight=None): return self.fit(X).transform(X)

def pipeline(name, with_cluster):
    clf = (DecisionTreeClassifier(max_depth=4, random_state=42) if name == 'Decision Tree'
           else RandomForestClassifier(n_estimators=300, random_state=42))
    mid = [('cluster', ClusterFeature(n_clusters=2, n_init=10, random_state=42))] if with_cluster else []
    return Pipeline([('scaler', StandardScaler())] + mid + [('clf', clf)])
