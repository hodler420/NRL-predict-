import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

N=10000

def points(rng,mean):
    tries=rng.poisson(np.asarray(mean)/5.5,N)
    return 4*tries+2*rng.binomial(tries,.75)

def margins(h,a,scores):
    rng=np.random.default_rng(7027)
    x,y=[points(rng,m) for m in scores]
    with st.expander('Winning margins & total points'):
        for t,m in [(h,x-y),(a,y-x)]:
            st.write(f'**{t}** · 1–12 by {((m>0)&(m<=12)).mean():.0%} · 13+ by {(m>=13).mean():.0%}'.replace(' by ',' pts  '))
        st.caption(f'Level after 80 minutes · {(x==y).mean():.1%}')
        for line in (39.5,43.5,47.5,51.5):
            over=(x+y>line).mean()
            st.write(f'**{line} points** · Over {over:.0%} · Under {1-over:.0%}')
        st.caption('10,000 regulation-time score simulations. The winner forecast also uses other models. Field goals and golden point are excluded here.')

def completed(d,names):
    return {(r.date.strftime('%Y-%m-%d'),names.get(r.home,r.home),names.get(r.away,r.away)):(int(r.home_score),int(r.away_score)) for r in d.itertuples() if r.date.year==2027}

def key(r):
    return (r.date,r.home,r.away)

@st.cache_data(show_spinner=False)
def season(draw,pred,done,teams):
    rng=np.random.default_rng(1727)
    ix={t:i for i,t in enumerate(teams)}
    pts=np.zeros((N,len(teams)),int)
    diff=pts.copy()
    rates=np.full((len(teams),len(teams)),22.)
    for (h,a),v in pred.items():
        rates[ix[h],ix[a]]=np.mean([v['scores'][0],pred[a,h]['scores'][1]])
    for r in draw.itertuples():
        i,j=ix[r.home],ix[r.away]
        if key(r) in done:
            x,y=done[key(r)]
        else:
            x,y=[points(rng,m) for m in pred.get((r.home,r.away),{'scores':[22,22]})['scores']]
        sign=np.sign(x-y)
        pts[:,i]+=1+sign
        pts[:,j]+=1-sign
        diff[:,i]+=x-y
        diff[:,j]+=y-x
    rank=np.lexsort((rng.random(pts.shape),-diff,-pts),axis=1)
    def play(i,j):
        m=points(rng,rates[i,j])-points(rng,rates[j,i])
        win=(m>0)|((m==0)&(rng.random(N)<.5))
        return np.where(win,i,j),np.where(win,j,i)
    a,b,c,d,e,f,g,h=rank[:,:8].T
    q1,l1=play(a,d)
    q2,l2=play(b,c)
    s1=play(l1,play(e,h)[0])[0]
    s2=play(l2,play(f,g)[0])[0]
    p1=play(q1,s2)[0]
    p2=play(q2,s1)[0]
    champ=play(p1,p2)[0]
    return pd.DataFrame([{'Club':t,'Top 8':(rank[:,:8]==i).sum()/N,'Grand final':((p1==i)|(p2==i)).mean(),'Premiers':(champ==i).mean()} for t,i in ix.items()]).sort_values('Premiers',ascending=False)

def accuracy(done):
    ledger=pd.read_csv(Path(__file__).with_name('preseason.csv'))
    rows=[]
    for r in ledger.itertuples():
        if key(r) not in done:continue
        x,y=done[key(r)]
        winner=r.home if x>y else r.away if y>x else 'Draw'
        rows.append({'Date':r.date,'Pick':r.pick,'Result':winner,'Correct':winner==r.pick,'Chance':r.chance})
    st.subheader('2027 tip record')
    st.caption(f'{len(ledger)} winner tips at 60% or higher were frozen on 17 Dec 2026. Updated forecasts can change. Only the original tips count here. A draw counts as a miss.')
    if not rows:
        st.info('Waiting for the first matching 2027 final score.')
        st.dataframe(ledger.head(10),hide_index=True)
        return
    records=pd.DataFrame(rows)
    st.metric('Correct tips',f"{records.Correct.sum()} / {len(rows)} · {records.Correct.mean():.1%}")
    st.dataframe(records.sort_values('Date',ascending=False),hide_index=True)
