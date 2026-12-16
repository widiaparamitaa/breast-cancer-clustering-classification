import os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix)

FEATURES = ['radius_mean','texture_mean','perimeter_mean','area_mean','smoothness_mean',
            'compactness_mean','concavity_mean','concave points_mean']
FEATURE_LABELS_ID = dict(zip(FEATURES, ['Jari-jari','Tekstur','Keliling','Luas','Kehalusan','Kekompakan','Kecekungan','Titik cekung']))
VARIABLE_INFO = [{'Variabel': f, 'Penjelasan': p} for f, p in zip(FEATURES, [
    'Rata-rata jarak dari pusat tumor ke tepinya, menggambarkan ukuran.', 'Rata-rata variasi tingkat keabuan citra.',
    'Rata-rata panjang keliling.', 'Rata-rata luas area.', 'Tingkat kehalusan batas atau permukaan.',
    'Tingkat kekompakan bentuk.', 'Tingkat cekungan pada batas.', 'Jumlah atau tingkat titik cekung pada batas.'])]

class ClusterFeature(KMeans):
    def transform(self, X): return np.column_stack([X, self.predict(X)])
    def fit_transform(self, X, y=None, sample_weight=None): return self.fit(X).transform(X)

def run_full_analysis(csv_path='breast_cancer_clean.csv', model_dir=None, rs=42):
    if not os.path.exists(csv_path):
        csv_path = 'dataset.csv'
    df = pd.read_csv(csv_path).drop(columns='id', errors='ignore').drop_duplicates().dropna().reset_index(drop=True)
    X, y = df[FEATURES], df.diagnosis.map({'B': 0, 'M': 1})
    Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.2, stratify=y, random_state=rs)
    scaler = StandardScaler().fit(Xa)
    S = scaler.transform(Xa)
    km = lambda k: KMeans(k, n_init=10, random_state=rs).fit(S)
    rows = []
    for k in range(2, 11):
        m = km(k)
        rows.append((k, m.inertia_, silhouette_score(S, m.labels_)))
    kmeans = km(2)
    cl, clt = kmeans.labels_, kmeans.predict(scaler.transform(Xt))
    pca = PCA(2).fit(S)
    name = {0: 'Benign (B)', 1: 'Malignant (M)'}
    pca_df = pd.DataFrame(pca.transform(S), columns=['PC1', 'PC2'])
    pca_df['Cluster'] = [f'Cluster {c}' for c in cl]
    pca_df['Diagnosis'] = ya.map(name).values
    diag = ya.map({0: 'B', 1: 'M'}).values

    models, cv, test, cms, roc = {}, {}, {}, {}, {}
    scores = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    for base, clf in [('Decision Tree', lambda: DecisionTreeClassifier(max_depth=4, random_state=rs)),
                      ('Random Forest', lambda: RandomForestClassifier(n_estimators=300, random_state=rs))]:
        for extra in (False, True):
            n = base + (' + Cluster' if extra else '')
            mid = [('cluster', ClusterFeature(n_clusters=2, n_init=10, random_state=rs))] if extra else []
            m = Pipeline([('scaler', StandardScaler())] + mid + [('clf', clf())])
            r = cross_validate(m, Xa, ya, scoring=scores, cv=StratifiedKFold(5, shuffle=True, random_state=rs))
            cv[n] = {s: r['test_' + s].mean() for s in scores}
            models[n] = m.fit(Xa, ya)
            p, pr = m.predict(Xt), m.predict_proba(Xt)[:, 1]
            test[n] = dict(accuracy=accuracy_score(yt, p), precision=precision_score(yt, p), recall=recall_score(yt, p),
                           f1=f1_score(yt, p), roc_auc=roc_auc_score(yt, pr))
            cms[n] = confusion_matrix(yt, p)
            fpr, tpr, _ = roc_curve(yt, pr)
            roc[n] = dict(fpr=fpr, tpr=tpr, auc=roc_auc_score(yt, pr))

    rf = models['Random Forest']
    err = Xt.copy()
    err['Cluster'] = clt
    err['Aktual'] = yt.map({0: 'B', 1: 'M'})
    err['Prediksi'] = pd.Series(rf.predict(Xt), index=Xt.index).map({0: 'B', 1: 'M'})
    err['Probabilitas_M'] = rf.predict_proba(Xt)[:, 1]
    err['Salah'] = err.Aktual != err.Prediksi
    err['Status'] = np.where(err.Salah, 'Salah', 'Benar')
    summary = err.groupby(['Cluster', 'Aktual'])['Salah'].agg(jumlah_data='size', jumlah_salah='sum').reset_index()
    return dict(df=df, tabel_k=pd.DataFrame(rows, columns=['K', 'WCSS', 'Silhouette']), kmeans=kmeans, scaler=scaler,
        clustering_metrics={'Silhouette': silhouette_score(S, cl), 'Davies-Bouldin': davies_bouldin_score(S, cl),
                            'Calinski-Harabasz': calinski_harabasz_score(S, cl), 'ARI vs Diagnosis': adjusted_rand_score(ya, cl)},
        pca_df=pca_df, pca_var_ratio=pca.explained_variance_ratio_,
        crosstab_count=pd.crosstab(cl, diag, rownames=['Cluster'], colnames=['Diagnosis'], margins=True),
        crosstab_pct=pd.crosstab(cl, diag, rownames=['Cluster'], colnames=['Diagnosis'], normalize='index').mul(100).round(2),
        cluster_profile=Xa.groupby(cl).mean().T, hasil_cv=pd.DataFrame(cv).T, hasil_test=pd.DataFrame(test).T,
        models=models, conf_matrices=cms, roc_data=roc,
        rf_importance=pd.Series(rf['clf'].feature_importances_, index=FEATURES).sort_values(ascending=False),
        err_df=err, err_summary=summary)
