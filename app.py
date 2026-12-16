import html
from season import season,accuracy,completed,key,margins
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from engine import train, features
from try_scorers import load_projections

st.set_page_config(page_title='League Predict • NRL', page_icon='🏉', layout='wide')
st.markdown('''<style>
.block-container{max-width:1100px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stHeader"]{background:transparent}
[data-testid="stToolbar"]{display:none}
h1{font-size:2.2rem!important;letter-spacing:-.06rem}
.eyebrow{color:#39ef87;font-weight:700;letter-spacing:.13rem;font-size:.75rem}
.match{background:linear-gradient(135deg,#15271e,#121c18);border:1px solid #2b4435;border-radius:18px;padding:20px;margin:10px 0 18px}
.meta{color:#abbcb1;font-size:.82rem;margin-bottom:18px}
.scoreboard{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:14px}
.team{font-size:1.08rem;font-weight:700}.right{text-align:right}
.score{font-size:2rem;font-weight:800;white-space:nowrap;color:#f3fff6}
.sub{font-size:.78rem;color:#b4c3b9;margin-top:5px}.bar{display:flex;height:7px;border-radius:9px;overflow:hidden;margin:17px 0 8px;background:#66776d}
.chances{display:flex;justify-content:space-between;font-size:.83rem;gap:8px}
.tip{margin-top:17px;border-top:1px solid #2b4435;padding-top:14px;line-height:1.5}.tag{color:#39ef87;font-weight:700}.muted{color:#b4c3b9}
@media(max-width:600px){.block-container{padding:1rem}.team{font-size:.9rem}.score{font-size:1.5rem}.match{padding:15px}.chances{font-size:.72rem}}
</style>''', unsafe_allow_html=True)
ROOT=Path(__file__).parent
NAMES={'Brisbane':'Broncos','Canberra':'Raiders','Canterbury':'Bulldogs','Cronulla':'Sharks','Dolphins':'Dolphins','Gold Coast':'Titans','Manly':'Sea Eagles','Melbourne':'Storm','Newcastle':'Knights','North Qld':'Cowboys','Parramatta':'Eels','Penrith':'Panthers','South Sydney':'Rabbitohs','St Geo Illa':'Dragons','Sydney':'Roosters','Warriors':'Warriors','Wests Tigers':'Tigers','Perth':'Bears'}
KEYS={v:k for k,v in NAMES.items()}
DISPLAY={'Bears':'Perth Bears','Tigers':'Wests Tigers'}
def name(t): return DISPLAY.get(t,t)
def esc(t): return html.escape(str(t))

@st.cache_data(ttl=3600)
def history():
    d=pd.read_csv(ROOT/'history.csv').drop_duplicates().dropna()
    d['date']=pd.to_datetime(d['date'],errors='raise')
    d=d[d.date.dt.date<=pd.Timestamp.now(tz='Australia/Brisbane').date()].sort_values('date')
    for c in ['home_score','away_score']:
        d[c]=pd.to_numeric(d[c],errors='raise')
        if (d[c]<0).any(): raise ValueError('Invalid score')
    return d

@st.cache_resource(show_spinner=False)
def fitted(d):
    model,_,metrics=train(d,'rugby league',pd.DataFrame({'home':[d.home.iloc[0]],'away':[d.away.iloc[0]]}))
    return model,metrics

@st.cache_data(show_spinner=False)
def forecast(d,pairs):
    model,metrics=fitted(d)
    known=set(d.home)|set(d.away)
    counts=pd.concat([d.home,d.away]).value_counts()
    valid=[p for p in pairs if all(counts.get(KEYS.get(t),0)>=10 for t in p)]
    if not valid:return {},metrics
    f=pd.DataFrame([{'home':KEYS[h],'away':KEYS[a]} for h,a in valid])
    _,_,_,x=features(d,f)
    probs=model.predict(x)
    rates=np.column_stack([r.predict(x) for r in model.reg])
    return {p:{'p':probs[i].tolist(),'scores':rates[i].tolist()} for i,p in enumerate(valid)},metrics

def pick(h,a,p):
    idx=0 if p[0]>=p[2] else 2
    chance=p[idx]; team=h if idx==0 else a
    if chance<.60:return 'No clear pick', 'This matchup is too close for a supported winner tip.',chance
    label='Stronger lean' if chance>=.70 else 'Moderate lean'
    return f'{name(team)} to win',f'{label} · {chance:.0%} model estimate. This is not a guaranteed result.',chance

def card(row, result=None, final=None):
    h,a=row['home'],row['away']
    date=pd.Timestamp(row['date']).strftime('%a %d %b')
    meta=f"{date} · {row.get('venue','')}".strip(' ·')
    if final is not None:
        center=f'{int(final[0])} – {int(final[1])}'; detail='<div class="tip"><span class="tag">Full time</span></div>';subtitle='Final score'
    elif result:
        p=result['p']; scores=result['scores']
        center=f'{int(2*round(scores[0]/2))} – {int(2*round(scores[1]/2))}';subtitle='Projected score'
        title,reason,_=pick(h,a,p)
        detail=f'''<div class="bar"><div style="width:{100*p[0]:.3f}%;background:#39ef87"></div><div style="width:{100*p[1]:.3f}%;background:#718176"></div><div style="width:{100*p[2]:.3f}%;background:#81abff"></div></div><div class="chances"><span>{esc(name(h))} {p[0]:.0%}</span><span>Draw {p[1]:.1%}</span><span>{esc(name(a))} {p[2]:.0%}</span></div><div class="tip"><span class="tag">{esc(title)}</span><br><span class="muted">{esc(reason)}</span><div class="sub">Expected total: {sum(scores):.0f} points · indicative, not an exact-score tip</div></div>'''
    else:
        center='— : —'; subtitle='Forecast unavailable'
        detail='<div class="tip"><span class="tag">No tip yet</span><br><span class="muted">Not enough NRL history for one of these teams. Perth Bears forecasts will become available once there is match data.</span></div>'
    st.markdown(f'''<div class="match"><div class="meta">{esc(meta)}</div><div class="scoreboard"><div class="team">{esc(name(h))}<div class="sub">Home</div></div><div style="text-align:center"><div class="score">{center}</div><div class="sub">{subtitle}</div></div><div class="team right">{esc(name(a))}<div class="sub">Away</div></div></div>{detail}</div>''',unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def scorer_data():
    return load_projections(ROOT)

@st.cache_data(show_spinner=False)
def adjusted(team,opp,factor):
    players,_=scorer_data()
    pool=json.loads((ROOT/'players_2026.json').read_text())['players']
    prior=sum(x['tries'] for x in pool)/sum(x['games'] for x in pool)
    rng=np.random.default_rng(2027)
    rows=[]
    for player in players[team]:
        rate=rng.gamma(player['tries']+5*prior,1/(player['games']+5),10000)
        hits=int(np.count_nonzero(rng.poisson(rate*factor)))
        rows.append(dict(player,hits=hits,probability=hits/10000))
    return sorted(rows,key=lambda x:-x['hits'])

def scorer_panel(row):
    with st.expander('Anytime try scorers · 10,000 simulations'):
        st.caption('Chance of scoring at least one try, IF SELECTED. Based on 2026 NRL appearances and tries, matched to the published 2027 squads. These are season-rate estimates, not confirmed match-day tips.')
        try:
            projections,info=scorer_data()
        except Exception:
            st.info('Player forecasts are temporarily unavailable. Match forecasts are unaffected.')
            return
        for team in [row['home'],row['away']]:
            st.markdown(f"**{name(team)}**")
            opp=row['away'] if team==row['home'] else row['home']
            factor=defence.get(KEYS[opp],1.)
            candidates=adjusted(team,opp,factor)
            st.caption(f'Against {name(opp)} · scoring rate adjustment {factor-1:+.0%}' if KEYS[opp] in defence else 'League-average defence assumed')
            if not candidates:
                st.info('No players with sufficient verified 2026 data for this squad.')
                continue
            for p in candidates[:3]:
                st.markdown(f"**{p['player']} — {p['probability']:.0%}**")
                st.progress(p['probability'])
                st.caption(f"{p['tries']} tries in {p['games']} appearances (2026) · scored in {p['hits']:,} of 10,000 simulated appearances")
            with st.expander(f'All available {name(team)} players'):
                st.dataframe(pd.DataFrame([{'Player':p['player'],'Anytime chance':f"{p['probability']:.0%}",'2026 tries':p['tries'],'2026 games':p['games']} for p in candidates]),hide_index=True,use_container_width=True)
        st.caption('Opponent adjustment uses recent points conceded. Position, minutes, injuries and selection probability are not modelled. Squad snapshot: '+info['checked']+'. Players with fewer than five appearances or unclear squad membership are omitted.')
        st.markdown('[2026 player stats](https://leagueunlimited.com/stats/players/?competition=1&season=30&sort=Apps) · [2027 squad source]('+info['source']+')')

st.markdown('<div class="eyebrow">LEAGUE PREDICT • NRL</div>',unsafe_allow_html=True)
st.title('NRL match centre')
st.write('Choose a round to compare scores, margins and anytime try scorers.')
try:
    d=history()
    fixtures=pd.DataFrame(json.loads((ROOT/'fixtures_2027.json').read_text()))
except Exception:
    st.error('Match data is temporarily unavailable. Please try again shortly.');st.stop()
st.caption(f"{len(d):,} completed matches · Results through {d.date.max():%d %b %Y}")
done=completed(d,NAMES)
against=pd.concat([d[['date','home','away_score']].set_axis(['date','club','points'],axis=1),d[['date','away','home_score']].set_axis(['date','club','points'],axis=1)]).sort_values('date')
recent=against.groupby('club').tail(10)
defence=(.5+.5*recent.groupby('club').points.mean()/recent.points.mean()).clip(.75,1.25).to_dict()
tab_draw,tips,sim,track,tab_builder,tab_results=st.tabs(['2027 draw','Best tips','Season','Accuracy','Match builder','Results'])
metrics=None
with tab_draw:
    c1,c2=st.columns([1,2])
    today=pd.Timestamp.now(tz='Australia/Brisbane').date()
    future=fixtures[pd.to_datetime(fixtures.date).dt.date>=today]
    next_round=int(future['round'].min()) if len(future) else 27
    rnd=c1.selectbox('Round',list(range(1,28)),index=next_round-1,format_func=lambda n:f'Round {n}')
    team=c2.selectbox('Team',['All teams']+sorted(KEYS),format_func=lambda x:name(x))
    rows=fixtures[fixtures['round']==rnd]
    if team!='All teams': rows=rows[(rows.home==team)|(rows.away==team)]
    st.caption('2027 forecasts use the latest completed results, not simulated future form. Dates follow the Australian draw; check the official draw for kickoff times and changes.')
    st.markdown('[Official NRL draw](https://www.nrl.com/draw/nrl-premiership) · [Published 2027 schedule](https://www.nrl.com/globalassets/2027-nrl-draw.pdf)')
    if rows.empty:st.info('This team has a bye this round. Choose another round to see its next game.')
    else:
        upcoming=rows[[key(r) not in done and pd.Timestamp(r.date).date()>=today for r in rows.itertuples()]]
        pairs=tuple(zip(upcoming.home,upcoming.away))
        try:
            with st.spinner('Preparing your match forecasts…'): predictions,metrics=forecast(d,pairs)
        except Exception:
            st.error('Forecasts are temporarily unavailable. Results and the draw are still available.');predictions={}
        supported=[(p,max(v['p'][0],v['p'][2])) for p,v in predictions.items() if max(v['p'][0],v['p'][2])>=.60]
        if supported:
            best,_=max(supported,key=lambda x:x[1]); title,_,chance=pick(*best,predictions[best]['p'])
            st.success(f'Best-supported pick in this view: {title} · {chance:.0%} model estimate')
        else:st.info('No clear winner tip in this view. A close game is a valid forecast.')
        for _,row in rows.iterrows():
            if key(row) in done:
                card(row,final=done[key(row)])
                continue
            if pd.Timestamp(row.date).date()<today:
                st.caption(f'{row.home} v {row.away} · awaiting result')
                continue
            v=predictions.get((row.home,row.away))
            card(row,v)
            if v:margins(name(row.home),name(row.away),v['scores'])
            scorer_panel(row)
with tips:
    st.subheader(f'Round {rnd} · strongest winner tips')
    st.caption('Uses the round and team filters on the draw. Minimum estimated win chance of 60%.')
    ranked=sorted(supported,key=lambda item:-item[1]) if not rows.empty else []
    if not ranked:st.info('No qualifying tips in this selection.')
    for (h,a),chance in ranked:
        title,_,_=pick(h,a,predictions[h,a]['p'])
        st.markdown(f'**{title} · {chance:.0%}**')
        st.progress(float(chance))
        st.caption(f'{name(h)} v {name(a)}')
with sim:
    st.subheader('2027 premiership race')
    st.caption('10,000 seasons including a top-eight finals series. Completed regular-season scores are locked in. Unrated games assume 22 points each. Finals use neutral venues. Ties in finals are split at random. Ladder ties use points difference then a random draw.')
    if st.button('Simulate season',type='primary'):
        allpred,_=forecast(d,tuple((h,a) for h in KEYS for a in KEYS if h!=a))
        table=season(fixtures,allpred,done,list(KEYS))
        leader=table.iloc[0]
        st.success(f"Most simulated titles · {leader.Club} {leader.Premiers:.1%}")
        for col in table.columns[1:]:table[col]=table[col].map('{:.1%}'.format)
        st.dataframe(table,hide_index=True,height=675)
with track:
    accuracy(done)
with tab_builder:
    st.subheader('Compare any two teams')
    st.caption('A hypothetical matchup, separate from the official draw.')
    b1,b2=st.columns(2)
    home=b1.selectbox('Home team',sorted(KEYS),index=sorted(KEYS).index('Broncos'))
    away=b2.selectbox('Away team',[t for t in sorted(KEYS) if t!=home])
    if st.button('Show forecast',type='primary',use_container_width=True):
        try:
            with st.spinner('Preparing forecast…'): pred,metrics=forecast(d,((home,away),))
            card({'home':home,'away':away,'date':pd.Timestamp.now(),'venue':'Hypothetical matchup'},pred.get((home,away)))
            if (home,away) in pred:margins(home,away,pred[home,away]['scores'])
            scorer_panel({'home':home,'away':away})
        except Exception:st.error('This forecast is temporarily unavailable. Please try again.')
with tab_results:
    st.subheader('Recent results')
    r1,r2=st.columns(2)
    year=r1.selectbox('Season',sorted(d.date.dt.year.unique(),reverse=True))
    team_result=r2.selectbox('Results team',['All teams']+sorted(set(d.home)|set(d.away)),format_func=lambda t:name(NAMES.get(t,t)))
    result=d[d.date.dt.year==year]
    if team_result!='All teams':result=result[(result.home==team_result)|(result.away==team_result)]
    st.caption('Showing the latest 20 completed games in this selection.')
    for _,r in result.tail(20).iloc[::-1].iterrows():card({'home':NAMES.get(r.home,r.home),'away':NAMES.get(r.away,r.away),'date':r.date},final=(r.home_score,r.away_score))
with st.expander('How to read these forecasts'):
    st.write('Win chances are model estimates, not verified betting hit rates. A 60% estimate still allows a substantial chance of losing. “Best-supported” compares only games in your selected view.')
    st.write('Scores are rounded averages from a separate scoring model. They are not exact-score bets and can disagree with the winner model in close games. A tip appears only when a team reaches a 60% estimated win chance; 70% is labelled a stronger lean.')
    st.write('These are early form-based forecasts. Team lists, injuries, transfers, weather, venue advantage, golden point and bookmaker prices are not separately modelled. Anytime try-scorer estimates use a separate 2026 player model, conditional on playing. No odds comparison means no claim of betting value.')
    st.write('Try scorers: each player receives 10,000 Gamma-Poisson simulations using 2026 tries and appearances. A five-appearance league-average prior reduces small-sample extremes. We count simulations with one or more tries, not total simulated tries. These estimates have not been backtested or calibrated; more simulations do not guarantee accuracy. They assume a similar role and playing time to 2026, with a defensive adjustment based on the last 10 games, shrunk halfway towards the league average and capped at ±25%. Multiple players can score, so their chances do not sum to 100%.')
    if metrics:
        st.write(f"Historical check: {metrics['accuracy']:.1%} correct winners across {metrics['test_matches']} held-out matches. This is past overall performance, not a tested hit rate for the tips above or a guarantee for 2027.")
    st.caption('Draw snapshot: official NRL 2027 schedule, checked 16 Dec 2026. Fixtures may change. Tips are optional research, never guaranteed wins.')
