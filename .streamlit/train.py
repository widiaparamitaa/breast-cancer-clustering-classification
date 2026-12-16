"""Melatih ulang model persis seperti notebook FP_DMV_rapi.ipynb, lalu menyimpannya."""
import joblib, core
from sklearn.decomposition import PCA
X_train, _, y_train, _ = core.split(core.load())
km, sc, S = core.kmeans(X_train, 2)
joblib.dump(sc, 'model/scaler.pkl'); joblib.dump(km, 'model/kmeans_model.pkl')
joblib.dump(PCA(2).fit(S), 'model/pca_model.pkl')
for name, file in [('Decision Tree','decision_tree'), ('Random Forest','random_forest')]:
    joblib.dump(core.pipeline(name, False).fit(X_train, y_train), f'model/{file}_pipeline.pkl')
print('5 model tersimpan di folder model/')
