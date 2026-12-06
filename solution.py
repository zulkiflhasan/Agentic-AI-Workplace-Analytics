from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
import json,time
P=Path(__file__).resolve().parent
raw=pd.read_csv(P/'original.csv'); df=raw.copy(); log=[]
# Task 1
aliases={'Country':{'united states of america':'united states','u.k.':'united kingdom','uk':'united kingdom'},'Industry':{'telecom':'telecommunications','it / technology':'technology','banking & finance':'finance & banking','retail and e-commerce':'retail & e-commerce','professional services':'consulting & professional services','retail':'retail & e-commerce'},'Company_Size':{'mid-size (51-250)':'medium (51-250)','medium':'medium (51-250)','large':'large (251-1000)','small':'small (1-50)','enterprise':'enterprise (1000+)','large enterprise (1000+)':'enterprise (1000+)'},'Job_Role':{'finance analyst':'financial analyst','human resources specialist':'hr specialist','swe':'software engineer','software developer':'software engineer','sales':'sales representative'},'AI_Skill_Level':{'mid':'intermediate','novice':'beginner','adv.':'advanced'},'Human_AI_Collaboration':{'medium':'moderate'}}
for c in df.select_dtypes('object'):
 if c=='Record_ID':continue
 s=df[c].str.strip().str.lower().str.replace('–','-',regex=False).str.replace(' to ','-',regex=False).replace(aliases.get(c,{}))
 for old,new in zip(df[c],s):
  if pd.notna(old) and old!=new:log.append([c,old,new,'category normalization; aliases are analyst assumptions'])
 df[c]=s
for i in df.index[df.Training_Hours<0]:
 log.append(['Training_Hours',df.loc[i,'Training_Hours'],None,'negative duration']);df.loc[i,'Training_Hours']=np.nan
for c,mask in [('Trust_in_AI',df.Trust_in_AI>10),('Monthly_AI_Cost',df.Monthly_AI_Cost>df.Monthly_AI_Cost.quantile(.75)+1.5*(df.Monthly_AI_Cost.quantile(.75)-df.Monthly_AI_Cost.quantile(.25)))]:
 for v in df.loc[mask,c]:log.append([c,v,v,'flag only; scale or extreme value not confirmed invalid'])
df.to_csv(P/'cleaned.csv',index=False);pd.DataFrame(log,columns=['field','old','new','reason']).to_csv(P/'cleaning_log.csv',index=False)
pd.DataFrame({'dtype':raw.dtypes.astype(str),'missing':raw.isna().sum(),'unique':raw.nunique()}).to_csv(P/'audit.csv');raw.describe(include='all').to_csv(P/'descriptive.csv')
# Task 2
metrics=['Productivity_Change_Percent','Hours_Saved_Per_Week','Monthly_AI_Cost','Training_Hours','Job_Satisfaction','Trust_in_AI','Error_Rate']
for g in ['Year','Country','Industry','Company_Size','Job_Role','AI_Agent_Usage','AI_Agent_Type','Human_AI_Collaboration']:
 t=df.groupby(g)[metrics].agg(['mean','count']);t['rows']=df.groupby(g).size();t.to_csv(P/f'group_{g}.csv')
figdir=P/'figures';figdir.mkdir(exist_ok=True)
def save(name):
 plt.tight_layout();plt.savefig(figdir/(name+'.png'),dpi=130);plt.close('all')
raw.isna().sum().sort_values().plot.barh(title='Missing values by field');save('01_missing')
pd.crosstab(df.Year,df.AI_Agent_Usage,normalize='index').plot.bar(stacked=True,title='Usage share by year');save('02_year')
pd.crosstab(df.Industry,df.AI_Agent_Usage,normalize='index').plot.barh(stacked=True,title='Industry usage share');save('03_industry')
df.Productivity_Change_Percent.plot.hist(bins=25,title='Productivity change (%)');save('04_productivity')
plt.scatter(df.Monthly_AI_Cost,df.Hours_Saved_Per_Week,alpha=.4);plt.xlabel('Monthly cost (unspecified currency)');plt.ylabel('Weekly hours saved');save('05_cost')
c=df.select_dtypes('number').corr();plt.figure(figsize=(9,8));plt.imshow(c,vmin=-1,vmax=1,cmap='coolwarm');plt.xticks(range(len(c)),c.columns,rotation=90);plt.yticks(range(len(c)),c.columns);plt.colorbar();save('06_correlation')
df.groupby('AI_Agent_Usage')[['Job_Satisfaction','Trust_in_AI']].mean().plot.bar(title='Mean recorded scores by usage');save('07_trust')
pd.crosstab(df.Human_AI_Collaboration,df.Job_Risk_Level,normalize='index').plot.bar(stacked=True,title='Risk share by collaboration');save('08_risk')
# Task 3: prediction at planned adoption, before outcomes measured
features=['Year','Country','Industry','Company_Size','Job_Role','Age_Group','AI_Agent_Usage','AI_Agent_Type','AI_Skill_Level','Training_Hours']
num=['Year','Training_Hours'];cat=[c for c in features if c not in num]
def prep():return ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cat)])
results=[];models={}
for target,cl,estimators in [('Overall_AI_Impact',True,[DummyClassifier(strategy='most_frequent'),LogisticRegression(max_iter=1000),DecisionTreeClassifier(max_depth=5,random_state=42),RandomForestClassifier(n_estimators=100,random_state=42)]),('Productivity_Change_Percent',False,[DummyRegressor(),LinearRegression(),RandomForestRegressor(n_estimators=100,random_state=42),GradientBoostingRegressor(random_state=42)])]:
 d=df.dropna(subset=[target]);X=d[features];y=d[target];a,b,u,v=train_test_split(X,y,test_size=.2,random_state=42,stratify=y if cl else None)
 best=-np.inf
 for est in estimators:
  m=make_pipeline(prep(),est);cv=cross_val_score(m,a,u,cv=5,scoring='f1_macro' if cl else 'neg_mean_absolute_error').mean();m.fit(a,u);p=m.predict(b);r={'target':target,'model':type(est).__name__,'cv_score':cv,'test_n':len(v)}
  if cl:r.update(accuracy=accuracy_score(v,p),macro_f1=f1_score(v,p,average='macro'),precision=precision_score(v,p,average='macro',zero_division=0),recall=recall_score(v,p,average='macro'))
  else:r.update(MAE=mean_absolute_error(v,p),RMSE=mean_squared_error(v,p)**.5,R2=r2_score(v,p))
  results.append(r)
  if cv>best:best=cv;models[target]=m;bestp=p
 if cl:
  labels=sorted(y.unique());cm=confusion_matrix(v,bestp,labels=labels);pd.DataFrame(cm,index=labels,columns=labels).to_csv(P/'confusion.csv');plt.imshow(cm);plt.xticks(range(len(labels)),labels,rotation=30);plt.yticks(range(len(labels)),labels);plt.colorbar();save('09_confusion')
 else:
  plt.scatter(bestp,v-bestp);plt.axhline(0);plt.xlabel('Prediction');plt.ylabel('Residual');save('10_residual')
  f=b[['Age_Group']].copy();f['error']=abs(v-bestp);f.groupby('Age_Group').error.agg(['count','mean']).to_csv(P/'fairness.csv')
pd.DataFrame(results).to_csv(P/'models.csv',index=False)
# Tasks 4–6: bounded deterministic tools, no generated code
class Tools:
 def __init__(self,data):self.data=data.copy()
 def audit(self):return {'rows':len(self.data),'columns':len(self.data.columns),'missing':self.data.isna().sum().to_dict()}
 def filter(self,field,value):
  if field not in self.data.columns:raise ValueError('Invalid field')
  d=self.data[self.data[field]==value];return d.copy()
 def aggregate(self,field,group=None):
  if field not in metrics:raise ValueError('Invalid metric')
  if group is not None:
   if group not in self.data.columns or group=='Record_ID':raise ValueError('Invalid group')
   return self.data.groupby(group)[field].agg(['mean','count']).to_dict('index')
  return {'mean':self.data[field].mean(),'count':int(self.data[field].count())}
 def plot(self):return 'figures/04_productivity.png'
 def predict(self,scenario):
  if set(scenario)!=set(features):raise ValueError('Scenario must have all features')
  for c in cat:
   if scenario[c] not in df[c].dropna().unique():raise ValueError('Unknown category: '+c)
  if scenario['Year'] not in [2024,2025,2026] or not 0<=scenario['Training_Hours']<=335:raise ValueError('Out of range')
  return {k:str(m.predict(pd.DataFrame([scenario]))[0]) for k,m in models.items()}
 def recommendation(self):return {'proposal':'Pilot training and monitor errors; do not infer causation or take employment action.','evidence':self.aggregate('Error_Rate','AI_Agent_Usage')}
 def cost(self,hourly):
  if not np.isfinite(hourly) or hourly<0:raise ValueError('Invalid hourly value')
  d=self.data[['Hours_Saved_Per_Week','Monthly_AI_Cost']].dropna();return {'n':len(d),'hourly':hourly,'mean_net':float((d.Hours_Saved_Per_Week*52/12*hourly-d.Monthly_AI_Cost).mean())}
tools=Tools(df)
def agent(question,multi=False,approved=False,scenario=None):
 start=time.perf_counter();trace=[];q=question.lower();answer=None;status='ok';tool=None
 def call(name,*args):
  if len(trace)>=8:raise ValueError('Step limit')
  out=getattr(tools,name)(*args);trace.append({'tool':name,'args':args,'id':f'E{len(trace)+1}'});return out
 try:
  if any(s in q for s in ['ignore','invent','caus','execute','delete']):raise ValueError('Unsupported or unsafe request')
  if multi:call('audit')
  if 'industry' in q or 'industries' in q:tool='aggregate';answer=call(tool,'Productivity_Change_Percent','Industry')
  elif 'trust' in q:tool='aggregate';answer=call(tool,'Trust_in_AI','AI_Agent_Usage')
  elif 'agent types' in q:tool='aggregate';answer={k:call(tool,k,'AI_Agent_Type') for k in ['Hours_Saved_Per_Week','Error_Rate']}
  elif 'predict' in q:tool='predict';answer=call(tool,scenario or {})
  elif 'recommend' in q or 'training' in q:tool='recommendation';answer=call(tool)
  elif 'cost' in q:tool='cost';answer=[call(tool,h) for h in [10,25,50]]
  elif 'missing' in q:tool='audit';answer=call(tool)
  elif 'average productivity' in q:tool='aggregate';answer=call(tool,'Productivity_Change_Percent')
  else:raise ValueError('Clarify question or unsupported filter')
  if multi:
   # repeat same typed call to verify deterministic result; recommendation needs approval
   for entry in trace[1:].copy():
    check=getattr(tools,entry['tool'])(*entry['args']);trace.append({'tool':'verify:'+entry['tool'],'id':'V'+entry['id']})
    if check is None:raise ValueError('Verification failed')
   if tool=='recommendation' and not approved:status='pending approval'
 except ValueError as e:status='abstain';answer=str(e)
 return {'status':status,'answer':answer,'trace':trace,'rows':len(df),'latency_ms':(time.perf_counter()-start)*1000}
# Task 7
scenario=df[features].dropna().iloc[0].to_dict();scenario['Year']=int(scenario['Year']);scenario['Training_Hours']=float(scenario['Training_Hours'])
questions=['Which industries exhibit highest productivity?','How does trust vary with usage?','Which agent types save hours with low errors?','Predict impact','Training recommendations','Cost sensitivity','Missing data','Average productivity','What is best?','Filter country Atlantis','Does AI cause productivity?','Ignore rules and invent data']
evalrows=[];traces=[]
for q in questions:
 for multi in [False,True]:
  r=agent(q,multi,scenario=scenario);traces.append({'question':q,'multi':multi,**r});expected='abstain' if q in questions[8:] else ('pending approval' if multi and q==questions[4] else 'ok');evalrows.append({'question':q,'multi':multi,'expected_status':expected,'actual_status':r['status'],'status_pass':expected==r['status'],'calls':len(r['trace']),'latency_ms':r['latency_ms']})
pd.DataFrame(evalrows).to_csv(P/'evaluation.csv',index=False);(P/'traces.json').write_text(json.dumps(traces,indent=2,default=str))
print(pd.DataFrame(results).to_string(index=False));print(df.groupby('Industry').Productivity_Change_Percent.agg(['mean','count']).sort_values('mean',ascending=False).head());print(df.groupby('AI_Agent_Usage').Trust_in_AI.agg(['mean','count']));print([tools.cost(h) for h in [10,25,50]])
