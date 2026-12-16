import base64, numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import *
from sklearn.tree import export_graphviz
from sklearn.decomposition import PCA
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
    return pd.read_csv('dataset.csv')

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

HERO = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 260"><circle cx="160" cy="130" r="120" fill="#F6DDE2"/>
<g fill="none" stroke="#C98A9B" stroke-width="2"><circle cx="72" cy="78" r="24"/><circle cx="254" cy="178" r="32"/><circle cx="250" cy="66" r="14"/></g>
<g fill="#8A2846"><circle cx="76" cy="81" r="7"/><circle cx="249" cy="183" r="11"/><circle cx="251" cy="65" r="4"/></g>
<path d="M118 224C150 170 204 112 196 70C190 36 130 36 124 70C116 112 170 170 202 224" fill="none" stroke="#B5546E" stroke-width="28" stroke-linejoin="round"/></svg>
'''
F = FEATURES

st.set_page_config(page_title='Breast Cancer Analytics', layout='wide')
st.markdown("""<style>
[data-testid=stSidebar]{background:#5C1A30}
[data-testid=stSidebar] *{color:#FBEFF1}
[data-testid=stMetric]{background:#fff;border:1px solid #F0DCE0;border-radius:14px;padding:16px;box-shadow:0 3px 14px #5c1a300d}
h1,h2,h3{font-family:Georgia,serif;color:#5C1A30}
.hero{display:flex;gap:32px;align-items:center;background:linear-gradient(110deg,#fff,#F8E6E9);border-radius:22px;padding:30px 40px;flex-wrap:wrap}
.hero div{flex:1;min-width:300px}.hero img{width:300px;max-width:100%}.hero h1{font-size:2.7rem;margin:0}
</style>""", unsafe_allow_html=True)
COL = {'B':'#D99AA8','M':'#7A1F3D','0':'#D99AA8','1':'#7A1F3D','2':'#8F8A8D','3':'#C4667E'}
SEQ = ['#7A1F3D','#C4667E','#E3AFBA','#8F8A8D','#4F3A43','#B08968','#D8CDD0','#A23E5C','#6D5A60','#F0CBD2']
px.defaults.color_discrete_sequence = SEQ

def show(fig):
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(t=45,l=10,r=10,b=10))
    st.plotly_chart(fig, use_container_width=True)

@st.cache_resource(show_spinner='Menghitung evaluasi model...')
def evaluate():
    Xa, Xt, ya, yt = split(load())
    saved = {'Decision Tree':'decision_tree', 'Random Forest':'random_forest'}
    models, cv, test = {}, {}, {}
    scores = ['accuracy','precision','recall','f1','roc_auc']
    for base, file in saved.items():
        for c in (False, True):
            n = base + (' + Cluster' if c else '')
            models[n] = pipeline(base, True).fit(Xa, ya) if c else pipeline(base, False).fit(Xa, ya)
            r = cross_validate(pipeline(base, c), Xa, ya, scoring=scores, cv=StratifiedKFold(5, shuffle=True, random_state=42))
            cv[n] = {s: r['test_'+s].mean() for s in scores}
            p, pr = models[n].predict(Xt), models[n].predict_proba(Xt)[:,1]
            test[n] = dict(accuracy=accuracy_score(yt,p), precision=precision_score(yt,p), recall=recall_score(yt,p),
                           f1=f1_score(yt,p), roc_auc=roc_auc_score(yt,pr))
    return Xa, Xt, ya, yt, models, pd.DataFrame(cv).T, pd.DataFrame(test).T

df = load()
Xa, Xt, ya, yt, models, cv, test = evaluate()
best = cv.f1.idxmax()
km, sc, S_train = kmeans(Xa, 2)
pca = PCA(2).fit(S_train)
S, cl = sc.transform(Xa), km.labels_
dy = ya.map({0:'B',1:'M'}).values
err = pd.DataFrame({'Cluster':km.predict(sc.transform(Xt)).astype(str), 'Aktual':yt.map({0:'B',1:'M'}).values,
    'Hasil':np.where(models['Random Forest'].predict(Xt)==yt, 'Benar', 'Salah')})
fn = err[(err.Aktual=='M') & (err.Hasil=='Salah')]

page = st.sidebar.radio('Navigasi', ['Overview','Exploratory Data Analysis','K-Means Clustering','Model Comparison',
                                     'Classification Analysis','Error Analysis','Prediction Demo'])
st.sidebar.caption('Final project Data Mining')
if page != 'Overview': st.title(page)

if page == 'Overview':
    img = base64.b64encode(HERO.encode()).decode()
    st.markdown(f'''<section class="hero"><div><h1>BREAST CANCER ANALYTICS</h1>
    <h3><i>Exploring Tumor Patterns Through Clustering and Machine Learning Classification</i></h3>
    <p>An interactive data analytics platform exploring breast tumor characteristics through unsupervised clustering and supervised machine learning classification.</p>
    <p><small>Dataset: Breast Cancer Wisconsin Diagnostic. Total samples: {len(df)}. Features: 8 mean tumor characteristics.<br>Analytical approach: K-Means, Decision Tree, Random Forest.</small></p></div>
    <img src="data:image/svg+xml;base64,{img}" alt="Pink ribbon dan ilustrasi sel"></section>''', unsafe_allow_html=True)
    st.write('Tujuan: melihat kelompok alami tumor tanpa label, membandingkannya dengan diagnosis, dan mengklasifikasikan Benign atau Malignant.')
    for c,(k,v) in zip(st.columns(4), [('Total samples',len(df)),('Benign',(df.diagnosis=='B').sum()),('Malignant',(df.diagnosis=='M').sum()),('Features',len(F))]):
        c.metric(k, v)
    a,b = st.columns(2)
    with a: show(px.pie(df, names='diagnosis', hole=.62, color='diagnosis', color_discrete_map=COL, title='Distribusi diagnosis'))
    with b:
        st.subheader('Key Findings')
        st.markdown(f'''- K-Means K=2 cukup sejalan dengan diagnosis (ARI {adjusted_rand_score(ya,cl):.3f}).
- Model utama menurut cross-validation: **{best}** (F1 {cv.f1[best]:.3f}).
- Pada data test: accuracy {test.accuracy[best]:.1%}, recall Malignant {test.recall[best]:.1%}.
- {(fn.Cluster=='0').sum()} dari {len(fn)} tumor ganas yang terlewat Random Forest berada di Cluster 0.''')
    st.subheader('Alur analisis')
    st.graphviz_chart('digraph{rankdir=LR;bgcolor=transparent;node[shape=box,style="rounded,filled",fillcolor="#F6DDE2",color="#8A2846"];"EDA"->"Preprocessing"->"K-Means Clustering"->"Classification"->"Error Analysis"}', use_container_width=True)

elif page == 'Exploratory Data Analysis':
    f = st.selectbox('Pilih fitur', F)
    m = df.groupby('diagnosis')[f].mean()
    for c,(k,v) in zip(st.columns(3), [('Rata-rata Benign',m.B),('Rata-rata Malignant',m.M),('Rasio M terhadap B',m.M/m.B)]): c.metric(k, f'{v:.4g}')
    a,b = st.columns(2)
    with a: show(px.box(df, x='diagnosis', y=f, color='diagnosis', color_discrete_map=COL, title='Boxplot'))
    with b: show(px.histogram(df, x=f, color='diagnosis', color_discrete_map=COL, barmode='overlay', title='Distribusi'))
    t1,t2,t3 = st.tabs(['Korelasi','Statistik deskriptif','Rata-rata per diagnosis'])
    with t1:
        show(px.imshow(df[F].corr(), text_auto='.2f', color_continuous_scale=['#FCF9F8','#D99AA8','#5C1A30'], height=600))
        st.info('Radius, perimeter, dan area berkorelasi hampir sempurna karena sama-sama mengukur ukuran.')
    t2.dataframe(df[F].describe().T, use_container_width=True)
    t3.dataframe(df.groupby('diagnosis')[F].mean().T, use_container_width=True)

elif page == 'K-Means Clustering':
    st.write('K-Means mengelompokkan data berdasarkan jarak ke pusat cluster. Model dibentuk dari data training terstandardisasi tanpa memakai diagnosis.')
    rows = []
    for i in range(2,11):
        m = kmeans(Xa,i)[0]; rows.append((i, m.inertia_, silhouette_score(S,m.labels_)))
    t = pd.DataFrame(rows, columns=['K','WCSS','Silhouette'])
    a,b = st.columns(2)
    with a: show(px.line(t, x='K', y='WCSS', markers=True, title='Elbow Method'))
    with b: show(px.line(t, x='K', y='Silhouette', markers=True, title='Silhouette Score'))
    k = st.slider('Eksplorasi jumlah K', 2, 10, 2)
    lab = kmeans(Xa,k)[0].labels_
    if k == 2: st.success('K = 2 adalah model utama, dipilih karena Silhouette Score tertinggi.')
    else: st.warning(f'K = {k} hanya eksplorasi. Model utama tetap K = 2.')
    for c,(n,v) in zip(st.columns(4), [('Silhouette',silhouette_score(S,lab)),('Davies-Bouldin',davies_bouldin_score(S,lab)),
                                        ('Calinski-Harabasz',calinski_harabasz_score(S,lab)),('ARI',adjusted_rand_score(ya,lab))]): c.metric(n, f'{v:.3f}')
    P = pca.transform(S); a,b = st.columns(2)
    with a: show(px.scatter(x=P[:,0], y=P[:,1], color=lab.astype(str), title='PCA menurut cluster', labels={'x':'PC1','y':'PC2','color':'Cluster'}))
    with b: show(px.scatter(x=P[:,0], y=P[:,1], color=dy, color_discrete_map=COL, title='PCA menurut diagnosis', labels={'x':'PC1','y':'PC2','color':'Diagnosis'}))
    a,b = st.columns(2)
    a.write('Cluster vs Diagnosis (data train)'); a.dataframe(pd.crosstab(lab,dy,margins=True), use_container_width=True)
    pct = pd.crosstab(lab,dy,normalize='index')*100
    b.write('Komposisi (%)'); b.dataframe(pct.round(2), use_container_width=True)
    prof = Xa.groupby(lab).mean()
    st.write('Profil rata-rata cluster'); st.dataframe(prof.T, use_container_width=True)
    for i in prof.index:
        size = 'lebih besar' if prof.radius_mean[i] > Xa.radius_mean.mean() else 'lebih kecil'
        cave = 'tinggi' if prof['concave points_mean'][i] > Xa['concave points_mean'].mean() else 'rendah'
        st.write(f'**Cluster {i}:** radius {size} dari rata-rata, concave points {cave}, {pct.loc[i].get("M",0):.1f}% Malignant.')

elif page == 'Model Comparison':
    st.info(f'Model utama dipilih dari 5-fold cross-validation pada data training, bukan dari hasil test: **{best}**.')
    for tab,(title,res) in zip(st.tabs(['Cross-validation','Testing']), [('Rata-rata 5-fold',cv),('Data test',test)]):
        with tab:
            for c,n in zip(st.columns(4), res.index): c.metric(n, f'{res.f1[n]:.3f}', 'F1-score', delta_color='off')
            long = res.reset_index().melt('index', var_name='Metrik', value_name='Skor')
            show(px.bar(long, x='Metrik', y='Skor', color='index', barmode='group', title=title, labels={'index':'Model'}, range_y=[0,1.02]))
            st.dataframe(res.style.format('{:.4f}'), use_container_width=True)
    st.write('Label cluster tidak meningkatkan skor cross-validation. Selisih pada data test berasal dari sedikit sampel, jadi belum menjadi bukti perbaikan.')

elif page == 'Classification Analysis':
    n = st.selectbox('Pilih model', list(models), index=list(models).index(best))
    cm = confusion_matrix(yt, models[n].predict(Xt)); a,b = st.columns(2)
    with a: show(px.imshow(cm, text_auto=True, x=['B','M'], y=['B','M'], labels=dict(x='Prediksi',y='Aktual'),
                           color_continuous_scale=['#FCF9F8','#C4667E','#5C1A30'], title='Confusion matrix'))
    with b:
        pick = st.multiselect('Kurva ROC', list(models), default=[n], key='roc'+n)
        fig = go.Figure(go.Scatter(x=[0,1], y=[0,1], line=dict(dash='dash',color='#bbb'), name='Acak'))
        for i,m in enumerate(pick):
            fpr,tpr,_ = roc_curve(yt, models[m].predict_proba(Xt)[:,1])
            fig.add_scatter(x=fpr, y=tpr, name=f'{m} (AUC {test.roc_auc[m]:.3f})', line_color=SEQ[i])
        fig.update_layout(xaxis_title='False Positive Rate', yaxis_title='True Positive Rate'); show(fig)
    st.error(f'False negative: {cm[1,0]} tumor Malignant diprediksi Benign. Recall penting karena kasus ganas yang terlewat dapat menunda pemeriksaan lanjutan.')
    st.dataframe(pd.DataFrame({m: dict(zip(['TN','FP','FN','TP'], confusion_matrix(yt, models[m].predict(Xt)).ravel())) | {'AUC':round(test.roc_auc[m],3)} for m in models}).T, use_container_width=True)
    top = st.radio('Feature importance Random Forest', [5,8], index=1, horizontal=True, format_func=lambda v:f'Top {v}')
    imp = pd.Series(models['Random Forest']['clf'].feature_importances_, F).nlargest(top).sort_values()
    show(px.bar(x=imp.values, y=imp.index, orientation='h', labels={'x':'Importance','y':''}))
    st.subheader('Decision Tree'); st.caption('Nilai batas dalam skala terstandardisasi. Gunakan tombol layar penuh untuk memperbesar.')
    st.graphviz_chart(export_graphviz(models['Decision Tree']['clf'], feature_names=F, class_names=['B','M'], filled=True, rounded=True), use_container_width=True)

elif page == 'Error Analysis':
    st.caption('Model Random Forest tanpa fitur cluster, data test.')
    for c,i in zip(st.columns(2), ['0','1']):
        d = err[err.Cluster==i]; c.metric(f'Cluster {i}', f'{len(d)} data', f'{(d.Hasil=="Benar").sum()} benar, {(d.Hasil=="Salah").sum()} salah', delta_color='off')
    g = err.groupby(['Cluster','Aktual','Hasil']).size().reset_index(name='Jumlah')
    show(px.bar(g, x='Cluster', y='Jumlah', color='Hasil', facet_col='Aktual', title='Hasil prediksi per cluster dan diagnosis aktual'))
    st.dataframe(g, use_container_width=True, hide_index=True)
    st.info(f'{(fn.Cluster=="0").sum()} dari {len(fn)} kasus Malignant yang terlewat berada di Cluster 0. Clustering membantu menandai kelompok yang lebih sulit dibedakan. Sampelnya kecil, dan fitur cluster tidak terbukti meningkatkan akurasi pada cross-validation.')

else:
    cols = st.columns(2)
    vals = {f: cols[i%2].slider(f, float(Xa[f].min()), float(Xa[f].max()), float(Xa[f].median()), format='%.4f') for i,f in enumerate(F)}
    X = pd.DataFrame([vals])[F]
    choice = st.radio('Model', ['Keduanya','Decision Tree','Random Forest'], horizontal=True)
    if st.button('Predict Tumor Classification', type='primary'):
        names = ['Decision Tree','Random Forest'] if choice=='Keduanya' else [choice]
        for c,n in zip(st.columns(len(names)), names):
            pr = models[n].predict_proba(X)[0]
            with c:
                st.metric(n, 'Malignant' if models[n].predict(X)[0] else 'Benign')
                show(px.bar(x=['Benign','Malignant'], y=pr, text=[f'{p:.1%}' for p in pr], range_y=[0,1.1], labels={'x':'','y':'Probabilitas'}))
        high = [f for f in F if X[f][0] > Xa[f].quantile(.75)]
        st.write('Fitur di atas kuartil ketiga data train: ' + (', '.join(high) or 'tidak ada') + '.')
        st.caption(f'Cluster K-Means untuk input ini: {km.predict(sc.transform(X))[0]}. Kombinasi slider yang tidak realistis dapat memberi hasil yang tidak bermakna.')
    st.warning('This dashboard is developed for educational and analytical purposes only. It is not intended to replace professional medical diagnosis.')
