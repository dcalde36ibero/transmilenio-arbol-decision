
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt, joblib

rng = np.random.default_rng(42)
estaciones = {"Portal 80":("Troncal Calle 80",1,3.0),"Portal Norte":("Troncal Autonorte",1,3.0),
 "Portal Américas":("Troncal Américas",1,2.8),"Portal Sur":("Troncal NQS Sur",1,2.8),
 "Portal Usme":("Troncal Caracas Sur",1,2.5),"Tercer Milenio":("Troncal Caracas",1,1.6),
 "Av. Jiménez":("Troncal Caracas",1,1.8),"Calle 72":("Troncal Caracas",0,1.5),
 "Calle 100":("Troncal Autonorte",0,1.4),"Ricaurte":("Troncal NQS",1,1.7)}
n = 6000
nom = rng.choice(list(estaciones), n)
df = pd.DataFrame({"estacion":nom})
df["troncal"]  = df.estacion.map(lambda e: estaciones[e][0])
df["transbordo"]= df.estacion.map(lambda e: estaciones[e][1])
peso = df.estacion.map(lambda e: estaciones[e][2]).to_numpy()
df["hora"] = rng.integers(5,23,n)
df["dia_semana"] = rng.integers(0,7,n)
df["festivo"] = (rng.random(n)<0.05).astype(int)
df["lluvia"] = (rng.random(n)<0.25).astype(int)
df["evento_masivo"] = (rng.random(n)<0.04).astype(int)
laboral = (df.dia_semana<5)&(df.festivo==0)
pico = ((df.hora.between(5,8))|(df.hora.between(17,19)))&laboral
df["validaciones_hora"] = (peso*(300+900*pico+250*df.lluvia+500*df.evento_masivo
    +150*df.transbordo-300*(~laboral))+rng.normal(0,250,n)).clip(30).round().astype(int)
df["frecuencia_buses_hora"] = rng.integers(10,60,n)
ratio = df.validaciones_hora/(df.frecuencia_buses_hora*35)*rng.normal(1,0.08,n)
df["validaciones_hora_previa"] = (df.validaciones_hora*rng.normal(1,0.15,n)).round().astype(int)
df = df.drop(columns=["validaciones_hora"])
df["congestion"] = pd.cut(ratio,[-1,0.9,1.6,1e9],labels=["Baja","Media","Alta"])
df.loc[rng.random(n)<0.02,"lluvia"]=np.nan
df.to_csv("dataset_transmilenio_sintetico.csv",index=False)

df = pd.read_csv("dataset_transmilenio_sintetico.csv")
df["lluvia"] = df.lluvia.fillna(0)
df["franja_pico"] = (df.hora.between(5,8)|df.hora.between(17,19)).astype(int)
df["fin_de_semana"] = (df.dia_semana>=5).astype(int)
X = pd.get_dummies(df.drop(columns=["congestion","troncal"]), columns=["estacion"])
y = df.congestion
Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.25,stratify=y,random_state=42)

gs = GridSearchCV(DecisionTreeClassifier(criterion="entropy",random_state=42),
  {"max_depth":[3,4,5,6,8],"min_samples_leaf":[5,20,50],"ccp_alpha":[0,0.001,0.005]},cv=5,scoring="f1_macro")
gs.fit(Xtr,ytr); arbol = gs.best_estimator_
print(gs.best_params_)
pred = arbol.predict(Xte)
print(classification_report(yte,pred)); print(confusion_matrix(yte,pred,labels=["Baja","Media","Alta"]))
print(export_text(arbol,feature_names=list(X.columns),max_depth=3))
print(pd.Series(arbol.feature_importances_,X.columns).nlargest(6))
plt.figure(figsize=(20,9)); plot_tree(arbol,feature_names=X.columns,class_names=arbol.classes_,filled=True,max_depth=3,fontsize=8)
plt.savefig("arbol_transmilenio.png",dpi=120,bbox_inches="tight")
joblib.dump((arbol,list(X.columns)),"modelo_arbol.joblib")
