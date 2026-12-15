import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import log_loss
from scipy.stats import poisson
from collections import defaultdict

def prepare(df):
    df=df.copy(); df['date']=pd.to_datetime(df.date,utc=True); df=df.sort_values('date'); return df

def features(df, fixtures=None):
    state=defaultdict(lambda: [1500.,[],[]]); rows=[]; labels=[]; scores=[]
    def vector(h,a):
        x,y=state[h],state[a]
        def avg(v): return np.mean(v[-10:]) if v else 0.
        return [x[0]-y[0],avg(x[1]),avg(x[2]),avg(y[1]),avg(y[2]),min(len(x[1]),10),min(len(y[1]),10)]
    for _, group in prepare(df).groupby('date',sort=True):
        for r in group.itertuples():
            rows.append(vector(r.home,r.away)); labels.append(0 if r.home_score>r.away_score else 2 if r.home_score<r.away_score else 1); scores.append([r.home_score,r.away_score])
        for r in group.itertuples():
            x,y=state[r.home],state[r.away]; p=1/(1+10**((y[0]-x[0]-50)/400)); z=20*((1 if r.home_score>r.away_score else 0 if r.home_score<r.away_score else .5)-p); x[0]+=z;y[0]-=z
            x[1].append(r.home_score);x[2].append(r.away_score);y[1].append(r.away_score);y[2].append(r.home_score)
    return np.array(rows),np.array(labels),np.array(scores),None if fixtures is None else np.array([vector(r.home,r.away) for r in fixtures.itertuples()])

class Ensemble:
    def __init__(self,sport): self.sport=sport
    def fit(self,X,y,s):
        self.models=[LogisticRegression(max_iter=2000),HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=2)]
        for m in self.models:m.fit(X,y)
        self.reg=[PoissonRegressor(alpha=1,max_iter=1000).fit(X,s[:,i]) for i in range(2)];return self
    def components(self,X):
        out=[]
        for m in self.models:
            p=np.zeros((len(X),3));p[:,m.classes_]=m.predict_proba(X);out.append(p)
        rates=np.column_stack([m.predict(X) for m in self.reg]);out.append(np.array([simulate(h,a,self.sport,10000,42)['prob'] for h,a in rates]));return np.array(out)
    def predict(self,X):return np.tensordot(self.weights,self.components(X),axes=1)

def simulate(h,a,sport,n=100000,seed=42):
    rng=np.random.default_rng(seed)
    if sport=='football': x=rng.poisson(h,n);y=rng.poisson(a,n)
    else:
        def score(m):
            t=rng.poisson(m/5.5,n);return 4*t+2*rng.binomial(t,.75)
        x,y=score(h),score(a)
    p=np.array([(x>y).mean(),(x==y).mean(),(x<y).mean()]);return {'prob':p,'mean':[float(x.mean()),float(y.mean())],'margin':float((x-y).mean())}

def train(df,sport,fixtures):
    X,y,s,F=features(df,fixtures);n=len(y);a=int(n*.6);b=int(n*.8)
    if n<150 or len(set(y[:a]))<2:raise ValueError('Need at least 150 completed matches and multiple outcomes in training data.')
    model=Ensemble(sport).fit(X[:a],y[:a],s[:a]);p=model.components(X[a:b]); candidates=[np.array([i,j,10-i-j])/10 for i in range(11) for j in range(11-i)];weights=min(candidates,key=lambda w:log_loss(y[a:b],np.tensordot(w,p,axes=1),labels=[0,1,2]));model=Ensemble(sport).fit(X[:b],y[:b],s[:b]);model.weights=weights;test=model.predict(X[b:]);base=np.tile(np.bincount(y[:b],minlength=3)/b,(n-b,1));metrics={'test_matches':n-b,'accuracy':float((test.argmax(1)==y[b:]).mean()),'log_loss':log_loss(y[b:],test,labels=[0,1,2]),'baseline_log_loss':log_loss(y[b:],base,labels=[0,1,2]),'brier':float(np.mean(np.sum((test-np.eye(3)[y[b:]])**2,axis=1))),'weights':weights.tolist()};model=Ensemble(sport).fit(X,y,s);model.weights=weights;return model,F,metrics
