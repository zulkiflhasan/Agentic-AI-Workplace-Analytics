import streamlit as st
from solution import df, agent, features, cat, metrics, Tools
import pandas as pd,json
st.title('Intelligent Workplace Analytics')
st.caption('Synthetic data • deterministic agent simulator • not for employment decisions')
d=df.copy()
for c in ['Year','Industry','Country','AI_Agent_Usage']:
 vals=sorted(df[c].dropna().unique());sel=st.sidebar.multiselect(c,vals,default=vals);d=d[d[c].isin(sel)]
cols=st.columns(5)
for col,(name,val) in zip(cols,[('Records',len(d)),('Productivity',d.Productivity_Change_Percent.mean()),('Hours saved',d.Hours_Saved_Per_Week.mean()),('Cost',d.Monthly_AI_Cost.mean()),('Error rate',d.Error_Rate.mean())]):col.metric(name,f'{val:.2f}')
st.bar_chart(d.groupby('Industry').Productivity_Change_Percent.mean());st.bar_chart(d.groupby('AI_Agent_Usage').Trust_in_AI.mean())
st.caption('Agent questions use the full dataset, independently of dashboard filters.')
q=st.text_input('Question','Which industries exhibit highest productivity?');scenario={}
with st.expander('Prediction scenario'):
 for c in features:
  if c in cat:scenario[c]=st.selectbox(c,sorted(df[c].dropna().unique()))
  elif c=='Year':scenario[c]=st.selectbox(c,[2024,2025,2026])
  else:scenario[c]=st.number_input(c,0.0,335.0,20.0)
if st.button('Run agent'):st.session_state['result']=agent(q,True,scenario=scenario)
if 'result' in st.session_state:
 r=st.session_state['result'];st.json(r)
 if r['status']=='pending approval':
  if st.button('Approve'):r['status']='approved';st.session_state['result']=r;st.rerun()
  if st.button('Reject'):r['status']='rejected';st.session_state['result']=r;st.rerun()
 st.download_button('Export report',json.dumps(r,default=str,indent=2),'report.json')
if st.button('Reset session'):st.session_state.clear();st.rerun()
