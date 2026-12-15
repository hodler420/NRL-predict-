import streamlit as st, pandas as pd, numpy as np
from pathlib import Path
from engine import train, simulate, features
st.set_page_config(page_title='LEAGUE PREDICT AI',layout='wide')
st.title('🏉 LEAGUE PREDICT AI PRO')
st.caption('NRL • historical ensemble • held-out testing')
f=st.file_uploader('Optional historical results CSV',type='csv')
if not f and not Path('history.csv').exists():
    st.warning('Historical data not available. Run the GitHub data workflow or upload a CSV. No predictions are fabricated.');st.stop()
try:
    d=pd.read_csv(f or 'history.csv').drop_duplicates().dropna(subset=['date','home','away','home_score','away_score'])
    d['date']=pd.to_datetime(d.date);d=d[d.date.dt.date<=pd.Timestamp.now(tz='Australia/Brisbane').date()]
    for c in ['home_score','away_score']: d[c]=pd.to_numeric(d[c],errors='raise'); assert (d[c]>=0).all()
    teams=sorted(set(d.home)|set(d.away));st.caption(f'{len(d)} completed matches | Latest: {d.date.max().date()}')
    @st.cache_resource
    def fit(d): return train(d,'rugby league',pd.DataFrame({'home':[d.home.iloc[0]],'away':[d.away.iloc[0]]}))
    h=st.selectbox('Home',teams);a=st.selectbox('Away',[t for t in teams if t!=h]);n=st.selectbox('Simulations',[10000,100000,1000000],index=1)
    if st.button('Train / backtest / predict'):
        m,_,metrics=fit(d);st.subheader('Held-out historical performance');st.json(metrics)
        _,_,_,X=features(d,pd.DataFrame({'home':[h],'away':[a]}));p=m.predict(X)[0];r=[float(v.predict(X)[0]) for v in m.reg];s=simulate(*r,'rugby league',n)
        st.subheader(f'{h} vs {a}');st.write(dict(home_win=float(p[0]),draw=float(p[1]),away_win=float(p[2])));st.write('Simulated mean scores',s['mean']);st.caption('Score simulation is simplified and does not model golden point, injuries or lineups. Ensemble outcome probabilities differ from simulated scores.')
except Exception as e: st.error(str(e))
