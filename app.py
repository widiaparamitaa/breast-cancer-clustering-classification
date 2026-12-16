import os, base64, numpy as np, pandas as pd, streamlit as st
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
    return pd.read_csv('dataset.csv' if os.path.exists('dataset.csv') else 'data/dataset.csv')

def split(df):
    return train_test_split(df[FEATURES], df.diagnosis.map({'B':0,'M':1}), test_size=0.2,
                            stratify=df.diagnosis, random_state=42)

@st.cache_resource(show_spinner=False)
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
mode = st.sidebar.selectbox('Mode tampilan', ['Auto (ikut perangkat)','Light Mode','Dark Mode'])
DARK = mode=='Dark Mode' or (mode.startswith('Auto') and getattr(st.context.theme,'type',None)=='dark')
BG,CARD,TX,HD,SOFT,LINE = (('#1B191B','#2A262A','#F7F0EE','#F2B8C6','#3A2A31','#4A3D43') if DARK
                           else ('#FCF9F8','#FFFFFF','#33222A','#5C1A30','#F8E6E9','#F0DCE0'))
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html,body,.stApp,.stApp *{{font-family:'Poppins',sans-serif}}
[data-testid=stIconMaterial]{{font-family:'Material Symbols Rounded'!important}}
.stApp{{background:{BG};color:{TX}}}
.stApp p,.stApp li,.stApp label,.stApp td,.stApp th{{font-size:16px}}
h1{{font-size:32px!important;color:{HD}}}h2,h3{{font-size:23px!important;color:{HD}}}
[data-testid=stSidebar]{{background:#5C1A30}}[data-testid=stSidebar] *{{color:#FBEFF1}}
[data-testid=stSidebar] [role=radiogroup]{{gap:10px}}
[data-testid=stSidebar] [role=radiogroup] label{{width:100%;padding:12px 14px;border-radius:12px;background:#ffffff12;cursor:pointer}}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){{background:#A23E5C}}
[data-testid=stSidebar] [role=radiogroup] p{{font-size:17px}}
[data-testid=stMetric],.card{{background:{CARD};border:1px solid {LINE};border-radius:14px;padding:18px}}
.card{{height:100%;min-height:200px}}.card h3{{margin:0;padding:0 0 8px}}
.hero{{display:flex;gap:28px;align-items:center;background:{SOFT};border-radius:20px;padding:30px 36px;flex-wrap:wrap;margin-bottom:16px}}
.hero div{{flex:1;min-width:280px}}.hero img{{width:260px;max-width:100%}}.hero h1{{font-size:36px!important}}.hero p{{font-size:19px!important}}
.note{{background:{SOFT};border-left:4px solid #8A2846;border-radius:8px;padding:12px 16px;margin:4px 0 20px;font-size:15px;line-height:1.7}}
.stApp header{{background:{BG}}}
.stApp h1,.stApp h2,.stApp h3{{color:{HD}!important}}
.stApp [data-testid=stMain] :is(p,li,label,span,th,td,div[data-testid=stMetricValue],button){{color:{TX}}}
[data-testid=stTable] table,[data-testid=stTable] :is(th,td){{background:{CARD}!important;color:{TX}!important;border-color:{LINE}!important}}
[data-testid=stTable]{{overflow-x:auto}}
[data-baseweb=select]>div,[data-baseweb=popover] :is(ul,li,div),.stApp [data-testid=stMain] button[kind]{{background:{CARD}!important;color:{TX}!important}}
[data-baseweb=popover] li *{{color:{TX}!important}}
[data-baseweb=select] *{{color:{TX}!important}}
[data-testid=stAlertContainer]{{background:{SOFT}!important}}
[data-testid=stSidebar] [data-baseweb=select]>div{{background:#7A2A45!important}}
[data-testid=stSidebar] [data-baseweb=select] *{{color:#FBEFF1!important}}
[data-testid=stSelectbox] [role=group],[data-testid=stSelectbox] input,[data-testid=stMultiSelect] :is([role=group],input,[data-baseweb=select]>div),[data-testid=stSelectboxVirtualDropdown],[data-testid=stSelectboxVirtualDropdown] *,[role=listbox],[role=option]{{background:{CARD}!important;color:{TX}!important}}
[data-testid=stSidebar] [data-testid=stSelectbox] :is([role=group],input){{background:#7A2A45!important;color:#FBEFF1!important}}
[role=option]:is(:hover,[data-focused]),[role=option]:is(:hover,[data-focused]) *{{background:{SOFT}!important}}
[data-testid=stTooltipContent],[data-testid=stTooltipContent] *{{background:{CARD}!important;color:{TX}!important}}
[data-testid=stElementToolbar] *{{color:{TX}}}
[data-testid=stMetricValue],[data-testid=stMetricValue] *{{font-size:30px!important;font-weight:600}}
[data-testid=stSidebar] [data-testid=stRadio],[data-testid=stSidebar] [data-testid=stRadio]>div,[data-testid=stSidebar] [role=radiogroup],[data-testid=stSidebar] [role=radiogroup]>*{{width:100%!important}}
[data-testid=stGraphVizChart] svg text[font-size="14.00"]{{font-size:14px!important}}
[data-testid=stGraphVizChart] svg text[font-size="18.00"]{{font-size:18px!important}}
[data-testid=stGraphVizChart] svg text[font-size="20.00"]{{font-size:20px!important}}
</style>""", unsafe_allow_html=True)
def note(t):
    E = [  # awal teks, awal bagian interpretasi, cara membaca tambahan, kesimpulan
     ('Setiap irisan','Benign (jinak)','',"Tumor jinak lebih banyak, tetapi kedua kelas cukup terwakili."),
     ('ARI mengukur',None,'',"Pola data sejalan dengan diagnosis, tetapi masih ada tumor ganas yang terlewat."),
     ('Dibaca dari',None,'Ikuti panah dari kiri ke kanan.',"Hasil klasifikasi tidak berhenti di skor; kesalahannya juga diperiksa."),
     ('Rata-rata',None,'Bandingkan ketiga kartu angka.',"Rasio di atas 1 berarti rata-rata lebih tinggi pada tumor ganas."),
     ('Garis tengah','Titik di luar','',"Makin sedikit tumpang tindih, makin berguna fitur ini."),
     ('Tinggi batang','Skewness','',"Daerah yang bertumpuk paling sulit dibedakan."),
     ('Nilai mendekati','Radius dengan','',"Radius, perimeter, dan area membawa informasi yang hampir sama."),
     ('count adalah','Skala area','',"Data perlu distandardisasi sebelum K-Means."),
     ('Kelompok M',None,'Bandingkan kolom B dan M pada tiap baris.',"Ukuran dan kecekungan paling membedakan."),
     ('WCSS','Di sini','',"Elbow saja belum cukup untuk menentukan K."),
     ('Silhouette bernilai','Tertinggi','',"K=2 adalah pilihan terbaik menurut Silhouette."),
     ('Untuk K=',None,'Tiap kartu adalah satu ukuran kualitas cluster.',"Nilai berubah mengikuti slider; model utama tetap K=2."),
     ('Satu titik','PC1 dan','',"PCA hanya alat gambar; cluster dibentuk dari 8 fitur."),
     ('Posisi titik','Bandingkan','',"Cluster mirip diagnosis, tetapi tidak sama persis."),
     ('Tabel kiri','Cluster ','',"Cluster bukan pengganti diagnosis."),
     ('Tiap kolom','Bandingkan','',"Kelompok dibedakan terutama oleh ukuran dan kecekungan."),
     ('Accuracy','Pada ','',f"Model utama adalah {best}, dipilih dari cross-validation."),
     ('Label cluster',None,'Bandingkan model dengan dan tanpa cluster.',"Fitur cluster belum terbukti memperbaiki model."),
     ('Baris adalah','Total benar','',"False positive adalah alarm palsu. False negative lebih berbahaya karena tumor ganas terlewat."),
     ('Kurva makin','AUC 1','',"Makin besar AUC, makin baik model memisahkan jinak dan ganas."),
     ('TN dan TP','Angka diambil','',"Perhatikan kolom FN: itulah tumor ganas yang terlewat."),
     ('Batang makin panjang berarti','Tiga teratas','',"Kecekungan dan ukuran adalah petunjuk utama model."),
     ('Mulai dari','Batas sudah','',"Prediksi diperoleh dari serangkaian pertanyaan ya atau tidak."),
     ('Panel','Cluster 0:','',"Lihat panel Malignant: kesalahan paling berisiko ada di Cluster 0."),
     ('Tabel merinci','Dari ','',"Cluster 0 perlu diperiksa lebih teliti, meski sampelnya kecil."),
     ('Batang menunjukkan perkiraan','Benign ','',"Ini hasil model untuk belajar, bukan diagnosis."),
     ('Tiap baris','Delapan','',"Variabel mencakup ukuran, tekstur, dan bentuk."),
    ]
    _, m, b, k = next(e for e in E if t.startswith(e[0]))
    if m and m in t:
        x, y = t.split(m, 1); b, t = x, m+y
    elif not b:
        b, t = t, 'Kelompok hasil clustering cukup cocok dengan diagnosis, dan model utama mengenali sebagian besar kasus.'
    st.markdown(f'<div class="note"><b>Cara membaca:</b> {b}<br><b>Interpretasi:</b> {t}<br><b>Kesimpulan:</b> {k}</div>', unsafe_allow_html=True)
COL = {'B':'#D99AA8','M':'#7A1F3D','0':'#D99AA8','1':'#7A1F3D','2':'#8F8A8D','3':'#C4667E'}
SEQ = ['#7A1F3D','#C4667E','#E3AFBA','#8F8A8D','#4F3A43','#B08968','#D8CDD0','#A23E5C','#6D5A60','#F0CBD2']
px.defaults.color_discrete_sequence = SEQ

if DARK: COL.update({'B':'#F6CDD6','M':'#D4587A','0':'#F6CDD6','1':'#D4587A'}); SEQ[:2] = ['#D4587A','#F2A7B9']
LOW = '#2A262A' if DARK else '#FCF9F8'
def show(fig):
    fig.update_layout(template='plotly_dark' if DARK else 'plotly_white', hoverlabel=dict(bgcolor=CARD, font_color=TX), legend_font_color=TX)
    fig.update_layout(font=dict(family='Poppins',size=14,color=TX), title_font_size=18, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', margin=dict(t=45,l=10,r=10,b=10))
    st.plotly_chart(fig, use_container_width=True, theme=None)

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
if page != 'Overview': st.title(page)

if page == 'Overview':
    img = base64.b64encode(HERO.encode()).decode()
    st.markdown(f'''<section class="hero"><div><h1>Analisis Karakteristik Tumor Payudara</h1>
<p>Eksplorasi karakteristik tumor payudara menggunakan metode clustering dan klasifikasi Machine Learning untuk memahami pola karakteristik tumor serta hasil prediksi diagnosis.</p></div>
<img src="data:image/svg+xml;base64,{img}" alt="Pita merah muda"></section>''', unsafe_allow_html=True)
    for c,h in zip(st.columns(2), ['<h3>Informasi Dataset</h3>Dataset: Breast Cancer Wisconsin Diagnostic<br>Jumlah sampel: 569<br>Jumlah variabel: 8 karakteristik tumor',
                                   '<h3>Metode Analisis</h3>K-Means Clustering<br>Decision Tree<br>Random Forest']):
        c.markdown(f'<div class="card">{h}</div>', unsafe_allow_html=True)
    st.write('')
    for c,(k,v) in zip(st.columns(4), [('Total samples',len(df)),('Benign',(df.diagnosis=='B').sum()),('Malignant',(df.diagnosis=='M').sum()),('Features',len(F))]):
        c.metric(k, v)
    a,b = st.columns(2)
    with a: show(px.pie(df, names='diagnosis', hole=.62, color='diagnosis', color_discrete_map=COL, title='Distribusi diagnosis'))
    with a:
        note('Setiap irisan menunjukkan porsi diagnosis. Benign (jinak) 357 sampel (62,7%) dan Malignant (ganas) 212 sampel (37,3%). Data agak tidak seimbang, sehingga model tidak cukup dinilai dari accuracy saja.')
    with b:
        st.subheader('Temuan utama')
        st.markdown(f'''- K-Means K=2 cukup sejalan dengan diagnosis (ARI {adjusted_rand_score(ya,cl):.3f}).
- Model utama menurut cross-validation: **{best}** (F1 {cv.f1[best]:.3f}).
- Pada data test: accuracy {test.accuracy[best]:.1%}, recall Malignant {test.recall[best]:.1%}.
- {(fn.Cluster=='0').sum()} dari {len(fn)} tumor ganas yang terlewat Random Forest berada di Cluster 0.''')
        note('ARI mengukur kecocokan cluster dengan diagnosis (1 berarti sama persis). F1 merangkum precision dan recall. Recall adalah persentase tumor ganas yang berhasil dikenali.')
    st.subheader('Penjelasan variabel')
    st.table(pd.DataFrame({'Variabel':F,'Arti':['Rata-rata jarak dari titik pusat tumor ke bagian tepinya. Menggambarkan ukuran tumor.',
        'Rata-rata variasi intensitas warna atau tingkat keabuan pada citra tumor. Menggambarkan tekstur tumor.','Rata-rata panjang keliling tumor.','Rata-rata luas area tumor.',
        'Menggambarkan tingkat kehalusan batas atau permukaan tumor.','Menggambarkan tingkat kekompakan bentuk tumor.','Menggambarkan tingkat cekungan pada bagian batas tumor.',
        'Menggambarkan jumlah atau tingkat titik-titik cekung pada batas tumor.']}).set_index('Variabel'))
    note('Tiap baris berisi nama kolom dan artinya. Delapan variabel ini menjadi masukan clustering dan klasifikasi.')
    st.caption('Nilai variabel berasal dari pengukuran citra sel tumor (inti sel), bukan pengukuran langsung pada tubuh pasien.')
    st.subheader('Alur analisis')
    st.graphviz_chart(f'digraph{{rankdir=LR;bgcolor=transparent;node[shape=box,style="rounded,filled",fillcolor="{SOFT}",color="#C4667E",fontcolor="{TX}",fontname="Poppins"];edge[color="#C4667E"];"EDA"->"Preprocessing"->"K-Means Clustering"->"Classification"->"Error Analysis"}}', use_container_width=True)
    note('Dibaca dari kiri ke kanan: data dieksplorasi, disiapkan, dikelompokkan, diklasifikasikan, lalu kesalahan prediksinya diperiksa.')

elif page == 'Exploratory Data Analysis':
    f = st.selectbox('Pilih fitur', F)
    m = df.groupby('diagnosis')[f].mean()
    for c,(k,v) in zip(st.columns(3), [('Rata-rata Benign',m.B),('Rata-rata Malignant',m.M),('Rasio M terhadap B',m.M/m.B)]): c.metric(k, f'{v:.4g}')
    note(f'Rata-rata {f} pada tumor ganas {m.M/m.B:.2f} kali tumor jinak.')
    a,b = st.columns(2)
    with a: show(px.box(df, x='diagnosis', y=f, color='diagnosis', color_discrete_map=COL, title='Boxplot'))
    with a:
        q=df.groupby('diagnosis')[f]; med=q.median(); hi=q.quantile(.75); iq=hi-q.quantile(.25)
        out={d:int(((df[f][df.diagnosis==d]>hi[d]+1.5*iq[d])|(df[f][df.diagnosis==d]<q.quantile(.25)[d]-1.5*iq[d])).sum()) for d in ['B','M']}
        note(f'Garis tengah kotak adalah median (B {med.B:.4g}, M {med.M:.4g}). Kotak memuat 50% data di tengah. Titik di luar garis adalah kemungkinan pencilan: {out["B"]} pada B dan {out["M"]} pada M. Semakin sedikit kotak bertumpang tindih, semakin kuat fitur ini membedakan.')
    with b: show(px.histogram(df, x=f, color='diagnosis', color_discrete_map=COL, barmode='overlay', title='Distribusi'))
    with b:
        sk=df[f].skew()
        note(f'Tinggi batang menunjukkan banyaknya sampel pada rentang nilai, warna menunjukkan diagnosis. Skewness keseluruhan {sk:.2f}: ' + ('ekor memanjang ke nilai besar.' if sk>.5 else 'sebaran relatif simetris.') + f' Nilai tengah M {"lebih tinggi" if med.M>med.B else "lebih rendah"} daripada B, dan daerah yang bertumpuk adalah nilai yang sulit dibedakan.')
    t1,t2,t3 = st.tabs(['Korelasi','Statistik deskriptif','Rata-rata per diagnosis'])
    with t1:
        show(px.imshow(df[F].corr(), text_auto='.2f', color_continuous_scale=[LOW,'#C4667E','#7A1F3D'], height=600))
        C=df[F].corr()
        note(f'Nilai mendekati 1 berarti dua variabel naik bersama, mendekati -1 berarti berlawanan, mendekati 0 berarti hampir tidak berhubungan linear. Radius dengan perimeter ({C.iloc[0,2]:.2f}) dan area ({C.iloc[0,3]:.2f}) sangat kuat karena sama-sama mengukur ukuran. Korelasi terendah {C.min().min():.2f}. Korelasi bukan berarti sebab-akibat.')
    t2.table(df[F].describe().T)
    with t2: note('count adalah jumlah data, mean rata-rata, std simpangan baku, 50% median, min dan max nilai ekstrem. Skala area jauh lebih besar daripada smoothness, sehingga data perlu distandardisasi.')
    t3.table(df.groupby('diagnosis')[F].mean().T)
    with t3: note('Kelompok M memiliki rata-rata lebih tinggi pada fitur ukuran dan kecekungan. Pada smoothness dan texture, selisih relatifnya lebih kecil.')

elif page == 'K-Means Clustering':
    st.write('K-Means mengelompokkan data berdasarkan jarak ke pusat cluster. Model dibentuk dari data training terstandardisasi tanpa memakai diagnosis.')
    rows = []
    for i in range(2,11):
        m = kmeans(Xa,i)[0]; rows.append((i, m.inertia_, silhouette_score(S,m.labels_)))
    t = pd.DataFrame(rows, columns=['K','WCSS','Silhouette'])
    a,b = st.columns(2)
    with a: show(px.line(t, x='K', y='WCSS', markers=True, title='Elbow Method'))
    with a:
        note('WCSS adalah total jarak kuadrat data ke pusat clusternya. Nilainya selalu turun saat K bertambah. Yang dicari adalah siku tempat penurunan melambat. Di sini sikunya tidak tegas, sehingga Silhouette ikut dipakai.')
    with b: show(px.line(t, x='K', y='Silhouette', markers=True, title='Silhouette Score'))
    with b:
        note(f'Silhouette bernilai -1 sampai 1, makin tinggi makin terpisah. Tertinggi pada K=2 ({t.Silhouette[0]:.3f}), sedangkan K=3 {t.Silhouette[1]:.3f}. Karena itu K=2 dipilih. Pemisahannya sedang, bukan sempurna.')
    k = st.slider('Eksplorasi jumlah K', 2, 10, 2)
    lab = kmeans(Xa,k)[0].labels_
    if k == 2: st.success('K = 2 adalah model utama, dipilih karena Silhouette Score tertinggi.')
    else: st.warning(f'K = {k} hanya eksplorasi. Model utama tetap K = 2.')
    for c,(n,v) in zip(st.columns(4), [('Silhouette',silhouette_score(S,lab)),('Davies-Bouldin',davies_bouldin_score(S,lab)),
                                        ('Calinski-Harabasz',calinski_harabasz_score(S,lab)),('ARI',adjusted_rand_score(ya,lab))]): c.metric(n, f'{v:.3f}')
    note(f'Untuk K={k}: Silhouette {silhouette_score(S,lab):.3f} (makin tinggi makin baik), Davies-Bouldin {davies_bouldin_score(S,lab):.3f} (makin rendah makin baik), Calinski-Harabasz {calinski_harabasz_score(S,lab):.1f} (makin tinggi makin baik, untuk membandingkan K), ARI {adjusted_rand_score(ya,lab):.3f} (kecocokan dengan diagnosis, 0 setara acak dan 1 sama persis).')
    P = pca.transform(S); a,b = st.columns(2)
    with a: show(px.scatter(x=P[:,0], y=P[:,1], color=lab.astype(str), title='PCA menurut cluster', labels={'x':'PC1','y':'PC2','color':'Cluster'}))
    with a:
        note(f'Satu titik mewakili satu sampel data train, warna menunjukkan cluster. PC1 dan PC2 merangkum {pca.explained_variance_ratio_.sum():.1%} variasi data. ' + ('Dua kelompok terlihat cukup terpisah, tetapi masih bersinggungan di perbatasan.' if k==2 else f'Dengan {k} cluster, kelompok dibagi lebih halus dan Silhouette lebih rendah daripada K=2.'))
    with b: show(px.scatter(x=P[:,0], y=P[:,1], color=dy, color_discrete_map=COL, title='PCA menurut diagnosis', labels={'x':'PC1','y':'PC2','color':'Diagnosis'}))
    with b:
        note('Posisi titiknya sama, tetapi warnanya diagnosis asli. Bandingkan dengan grafik cluster: daerah yang warnanya bercampur adalah sampel yang sulit dipisahkan.')
    a,b = st.columns(2)
    a.write('Cluster vs Diagnosis (data train)'); a.table(pd.crosstab(lab,dy,margins=True))
    pct = pd.crosstab(lab,dy,normalize='index')*100
    b.write('Komposisi (%)'); b.table(pct.round(2))
    mm=pct.get('M'); top_i=mm.idxmax(); low_i=mm.idxmin()
    note(f'Tabel kiri berisi jumlah sampel, tabel kanan persentase per cluster (tiap baris 100%). Cluster {top_i} paling banyak berisi Malignant ({mm[top_i]:.1f}%), Cluster {low_i} paling sedikit ({mm[low_i]:.1f}%). Cluster bukan diagnosis.')
    prof = Xa.groupby(lab).mean()
    st.write('Profil rata-rata cluster'); st.table(prof.T)
    note('Tiap kolom adalah rata-rata nilai asli anggota cluster. Bandingkan antar kolom: nilai ukuran dan kecekungan yang lebih tinggi menandakan profil yang lebih dekat dengan tumor ganas. Ringkasannya ada di bawah.')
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
            st.table(res.style.format('{:.4f}'))
            w=res.f1.idxmax()
            note(f'Accuracy: persentase prediksi benar. Precision: dari yang diprediksi ganas, berapa yang benar ganas. Recall: dari yang benar ganas, berapa yang terdeteksi. F1: gabungan precision dan recall. ROC-AUC: kemampuan membedakan dua kelas. Pada {title.lower()}, F1 tertinggi diraih {w} ({res.f1[w]:.4f}) dan ROC-AUC tertinggi {res.roc_auc.idxmax()} ({res.roc_auc.max():.4f}). Grafik batang dan kartu memuat angka yang sama dengan tabel.')
    note('Label cluster tidak meningkatkan skor cross-validation. Selisih pada data test berasal dari sedikit sampel, jadi belum menjadi bukti perbaikan.')

elif page == 'Classification Analysis':
    n = st.selectbox('Pilih model', list(models), index=list(models).index(best))
    cm = confusion_matrix(yt, models[n].predict(Xt)); a,b = st.columns(2)
    with a: show(px.imshow(cm, text_auto=True, x=['B','M'], y=['B','M'], labels=dict(x='Prediksi',y='Aktual'),
                           color_continuous_scale=[LOW,'#C4667E','#7A1F3D'], title='Confusion matrix'))
    with a:
        note(f'Baris adalah diagnosis asli, kolom prediksi. Kiri atas {cm[0,0]}: jinak diprediksi jinak (benar). Kanan atas {cm[0,1]}: jinak diprediksi ganas (salah). Kiri bawah {cm[1,0]}: ganas diprediksi jinak (salah, paling berisiko). Kanan bawah {cm[1,1]}: ganas diprediksi ganas (benar). Total benar {cm[0,0]+cm[1,1]} dari {cm.sum()}.')
    with b:
        pick = st.multiselect('Kurva ROC', list(models), default=[n], key='roc'+n)
        fig = go.Figure(go.Scatter(x=[0,1], y=[0,1], line=dict(dash='dash',color='#bbb'), name='Acak'))
        for i,m in enumerate(pick):
            fpr,tpr,_ = roc_curve(yt, models[m].predict_proba(Xt)[:,1])
            fig.add_scatter(x=fpr, y=tpr, name=f'{m} (AUC {test.roc_auc[m]:.3f})', line_color=SEQ[i])
        fig.update_layout(xaxis_title='False Positive Rate', yaxis_title='True Positive Rate'); show(fig)
        note('Kurva makin dekat ke pojok kiri atas makin baik, garis putus-putus setara tebakan acak. AUC 1 berarti sempurna dan 0,5 acak. ' + ', '.join(f'{m}: AUC {test.roc_auc[m]:.3f}' for m in pick) + '.')
    st.error(f'False negative: {cm[1,0]} tumor Malignant diprediksi Benign. Recall penting karena kasus ganas yang terlewat dapat menunda pemeriksaan lanjutan.')
    st.table(pd.DataFrame({m: dict(zip(['TN','FP','FN','TP'], confusion_matrix(yt, models[m].predict(Xt)).ravel())) | {'AUC':round(test.roc_auc[m],3)} for m in models}).T)
    note('TN dan TP adalah prediksi benar, FP alarm palsu, FN tumor ganas yang terlewat. Makin kecil FN makin baik untuk mendeteksi keganasan. Angka diambil dari data test (114 sampel).')
    top = st.radio('Feature importance Random Forest', [5,8], index=1, horizontal=True, format_func=lambda v:f'Top {v}')
    imp = pd.Series(models['Random Forest']['clf'].feature_importances_, F).nlargest(top).sort_values()
    show(px.bar(x=imp.values, y=imp.index, orientation='h', labels={'x':'Importance','y':''}))
    note(f'Batang makin panjang berarti makin sering membantu Random Forest memisahkan kelas. Tiga teratas: ' + ', '.join(f'{i} ({v:.3f})' for i,v in imp[::-1].head(3).items()) + '. Fitur ukuran saling berkorelasi sehingga kontribusinya terbagi. Ini bukan hubungan sebab-akibat.')
    st.subheader('Decision Tree')
    depth = st.slider('Kedalaman yang ditampilkan', 1, 4, 2)
    pipe = models['Decision Tree']; T = pipe['clf'].tree_; sc0 = pipe['scaler']
    dot = ['digraph{bgcolor=transparent;nodesep=0.15;ranksep=0.45;node[shape=box,style="rounded,filled",color="#C4667E",fontname="Poppins",fontsize=20,fontcolor="#33222A",margin="0.7,0.1"];edge[color="#C4667E",fontname="Poppins",fontsize=18,fontcolor="'+TX+'"]']
    def walk(i, d):
        v = T.value[i][0]; j = int(v.argmax()); info = f'{T.n_node_samples[i]} sampel\\n{v[j]/v.sum():.0%} {["Benign","Malignant"][j]}'
        leaf = T.children_left[i] < 0
        if leaf or d == depth:
            dot.append(f'n{i}[label="{"Prediksi" if leaf else "Mayoritas"}: {["Benign","Malignant"][j]}\\n{info}",fillcolor="{["#F6DDE2","#D99AA8"][j]}"]'); return
        k = T.feature[i]; thr = T.threshold[i]*sc0.scale_[k] + sc0.mean_[k]
        dot.append(f'n{i}[label="{F[k]}\\n<= {thr:.4g} ?\\n{info}",fillcolor="#FFF8F6"]')
        for child, text in ((T.children_left[i],'Ya'), (T.children_right[i],'Tidak')):
            dot.append(f'n{i}->n{child}[label=" {text}"]'); walk(child, d+1)
    walk(0, 0)
    st.graphviz_chart('\n'.join(dot)+'}', use_container_width=True)
    note('Mulai dari kotak paling atas. Jawab pertanyaan tentang nilai tumor: ikuti "Ya" jika nilainya kurang dari atau sama dengan batas, "Tidak" jika lebih. Ulangi sampai kotak akhir, yaitu prediksi diagnosis. Batas sudah dikembalikan ke satuan asli. Model aslinya berkedalaman 4 dan tidak diubah. Kotak "Mayoritas" berarti cabangnya masih berlanjut.')

elif page == 'Error Analysis':
    st.caption('Model Random Forest tanpa fitur cluster, data test.')
    for c,i in zip(st.columns(2), ['0','1']):
        d = err[err.Cluster==i]; c.metric(f'Cluster {i}', f'{len(d)} data', f'{(d.Hasil=="Benar").sum()} benar, {(d.Hasil=="Salah").sum()} salah', delta_color='off')
    g = err.groupby(['Cluster','Aktual','Hasil']).size().reset_index(name='Jumlah')
    show(px.bar(g, x='Cluster', y='Jumlah', color='Hasil', facet_col='Aktual', title='Hasil prediksi per cluster dan diagnosis aktual'))
    e0=err[err.Cluster=='0']; e1=err[err.Cluster=='1']
    note(f'Panel memisahkan diagnosis asli, batang menunjukkan cluster, warna menunjukkan benar atau salah. Cluster 0: {(e0.Hasil=="Salah").sum()} salah dari {len(e0)}. Cluster 1: {(e1.Hasil=="Salah").sum()} salah dari {len(e1)}. Total salah {(err.Hasil=="Salah").sum()} dari {len(err)}.')
    st.table(g)
    note(f'Tabel merinci jumlah pada grafik. Dari {(err.Aktual=="M").sum()} tumor ganas, {len(fn)} terlewat. Di Cluster 0, {len(fn[fn.Cluster=="0"])} dari {((err.Cluster=="0")&(err.Aktual=="M")).sum()} tumor ganas terlewat: profilnya mirip tumor jinak.')
    st.info(f'{(fn.Cluster=="0").sum()} dari {len(fn)} kasus Malignant yang terlewat berada di Cluster 0. Clustering membantu menandai kelompok yang lebih sulit dibedakan. Sampelnya kecil, dan fitur cluster tidak terbukti meningkatkan akurasi pada cross-validation.')

else:
    st.write('Cara pakai: geser delapan nilai di bawah, pilih model, lalu klik tombol prediksi. Nilai awal adalah median data train.')
    ID = ['Jari-jari','Tekstur','Keliling','Luas','Kehalusan','Kekompakan','Kecekungan','Titik cekung']
    cols = st.columns(2)
    vals = {f: cols[i%2].slider(f'{ID[i]} ({f})', float(Xa[f].min()), float(Xa[f].max()), float(Xa[f].median()), format='%.4f') for i,f in enumerate(F)}
    X = pd.DataFrame([vals])[F]
    choice = st.radio('Model', ['Keduanya','Decision Tree','Random Forest'], horizontal=True)
    if st.button('Predict Tumor Classification', type='primary'):
        names = ['Decision Tree','Random Forest'] if choice=='Keduanya' else [choice]
        for c,n in zip(st.columns(len(names)), names):
            pr = models[n].predict_proba(X)[0]
            with c:
                st.metric(n, 'Malignant' if models[n].predict(X)[0] else 'Benign')
                show(px.bar(x=['Benign','Malignant'], y=pr, text=[f'{p:.1%}' for p in pr], range_y=[0,1.1], labels={'x':'','y':'Probabilitas'}))
                note(f'Batang menunjukkan perkiraan model untuk tiap kelas (total 100%): Benign {pr[0]:.1%}, Malignant {pr[1]:.1%}. Kelas yang lebih tinggi menjadi hasil prediksi. Probabilitas ini bukan peluang medis seseorang sakit.')
        high = [f for f in F if X[f][0] > Xa[f].quantile(.75)]
        st.write('Fitur di atas kuartil ketiga data train: ' + (', '.join(high) or 'tidak ada') + '.')
        st.caption(f'Cluster K-Means untuk input ini: {km.predict(sc.transform(X))[0]}. Kombinasi slider yang tidak realistis dapat memberi hasil yang tidak bermakna.')
    st.warning('Hasil ini demonstrasi model untuk tujuan edukasi, bukan diagnosis medis. This dashboard is developed for educational and analytical purposes only. It is not intended to replace professional medical diagnosis.')
