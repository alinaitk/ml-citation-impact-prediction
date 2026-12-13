import json, pathlib, zipfile
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib, sklearn
P=pathlib.Path(__file__).resolve().parent
raw=pd.read_csv(P/'ml_with_target_cleaned.csv.gz',usecols=['id','year','high_impact','title','abstract','keywords'],dtype={'id':str})
f=pd.read_csv(P/'stage3_extended_features.csv.gz',dtype={'id':str})
c=json.load(open(P/'stage3_extended_config.json'))
assert raw.id.is_unique and f.id.is_unique and set(raw.id)==set(f.id)
df=f.merge(raw,on=['id','year','high_impact'],validate='one_to_one'); assert len(df)==len(raw)
df['keywords_text']=df.keywords.apply(lambda x:' '.join(json.loads(x)) if isinstance(x,str) else '')
texts=['title','abstract','keywords_text']; cats=['doc_type','venue']; nums=[x for x in c['recommended'] if x not in cats]
for col in texts: df[col]=df[col].fillna('')
parts={'train':df[df.year.isin([2015,2016])],'val':df[df.year.eq(2017)],'test':df[df.year.eq(2018)]}
assert sum(map(len,parts.values()))==len(df)
D=P/'combined_model_data'; D.mkdir(exist_ok=True)
blocks={k:[] for k in parts}; transformers={}; names=[]
for name,t,cols in [('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),nums),('categories',OneHotEncoder(handle_unknown='ignore'),cats)]+[(col,TfidfVectorizer(min_df=5,max_features=10000,ngram_range=(1,2),sublinear_tf=True),col) for col in texts]:
 t.fit(parts['train'][cols]); transformers[name]=t
 names.extend([name+'__'+str(x) for x in t.get_feature_names_out()])
 for k,d in parts.items(): blocks[k].append(sp.csr_matrix(t.transform(d[cols])))
for k,d in parts.items():
 X=sp.hstack(blocks[k],format='csr'); assert X.shape==(len(d),len(names)) and np.isfinite(X.data).all()
 sp.save_npz(D/f'X_{k}.npz',X); np.save(D/f'y_{k}.npy',d.high_impact.to_numpy(dtype=np.int64)); d[['id','year','high_impact']].to_csv(D/f'rows_{k}.csv',index=False)
 print(k,X.shape,X.nnz,flush=True)
json.dump({'numeric':nums,'categorical':cats,'text':texts,'feature_names':names,'sklearn_version':sklearn.__version__},open(D/'config.json','w'),ensure_ascii=False)
joblib.dump(transformers,D/'transformers.joblib',compress=3)
df[['id','year','high_impact']+nums+cats+texts].to_csv(P/'stage3_combined_features.csv.gz',index=False)
(D/'README.txt').write_text('Train: 2015–2016; val: 2017; test: 2018.\nX = scipy.sparse.load_npz("X_train.npz"); y = numpy.load("y_train.npy").\nSame for val/test. rows_*.csv gives exact row order. Select models on val only. Test only after selection. Do not densify matrices. For final refit on train+val, refit preprocessing on train+val from raw table. transformers.joblib is optional, load only trusted files with matching sklearn version.\n',encoding='utf-8')
with zipfile.ZipFile(P/'stage3_combined_sparse.zip','w',compression=zipfile.ZIP_STORED) as z:
 for p in D.iterdir(): z.write(p,p.name)
