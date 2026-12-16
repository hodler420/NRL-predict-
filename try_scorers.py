"""2026 season-rate baseline, conditional on playing; not a calibrated market model."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import numpy as np

SIMULATIONS = 10_000
MIN_GAMES = 5
PRIOR_GAMES = 5
TEAM_KEYS = dict(zip(
    ['Brisbane Broncos','Canberra Raiders','Canterbury Bulldogs','Cronulla Sharks','Dolphins','Gold Coast Titans','Manly-Warringah Sea Eagles','Melbourne Storm','Newcastle Knights','North Queensland Cowboys','Parramatta Eels','Penrith Panthers','St George Illawarra Dragons','South Sydney Rabbitohs','Sydney Roosters','Warriors','Wests Tigers','PERTH BEARS'],
    ['Broncos','Raiders','Bulldogs','Sharks','Dolphins','Titans','Sea Eagles','Storm','Knights','Cowboys','Eels','Panthers','Dragons','Rabbitohs','Roosters','Warriors','Tigers','Bears']))

def normalise(value):
    return re.sub('[^a-z]', '', unicodedata.normalize('NFKD', value.split('†')[0]).lower())

ALIASES = {normalise(k):normalise(v) for k,v in {
    'Will Warbrick':'William Warbrick','Joe Roddy':'Joseph Roddy','Matt Timoko':'Matthew Timoko','Matty Nicholson':'Matthew Nicholson',
    'Tom Hazelton':'Thomas Hazelton','William Kennedy':'Will Kennedy','Dom Young':'Dominic Young',
    'Matt Arthur':'Matthew Arthur','Tom Chester':'Tomas Chester','Tom Jenkins':'Thomas Jenkins',
    'Clint Gutherson':'Clinton Gutherson','Loko Pasifiki Tonga':'Loko Jnr Pasifiki Tonga',
    'Phil Sami':'Phillip Sami','Ed Kosi':'Edward Kosi','Sam Healey':'Samuel Healey',
    'Jensen Taumoepeau':'Jenson Taumoepeau','Braden Uele':'Braden Hamlin-Uele',
}.items()}

def simulate_player(tries, games, prior_rate, seed):
    if games < MIN_GAMES or tries < 0 or prior_rate <= 0:
        raise ValueError('Insufficient or invalid player data')
    rng = np.random.default_rng(seed)
    # Gamma-Poisson posterior predictive: five appearances of league-average prior.
    rates = rng.gamma(tries + PRIOR_GAMES * prior_rate,
                      1 / (games + PRIOR_GAMES), SIMULATIONS)
    counts = rng.poisson(rates)
    hits = int(np.count_nonzero(counts >= 1))
    return {'probability':hits / SIMULATIONS, 'hits':hits, 'simulations':SIMULATIONS}

def load_projections(root=None):
    root = Path(root) if root else Path(__file__).parent
    data = json.loads((root/'players_2026.json').read_text())
    rosters = json.loads((root/'rosters_2027.json').read_text())
    players = data['players']
    if data['season'] != 2026 or not players:
        raise ValueError('2026 data required')
    keys = [normalise(p['player']) for p in players]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate player records')
    for p in players:
        if p['season'] != 2026 or not isinstance(p['games'],int) or p['games'] <= 0 or not isinstance(p['tries'],int) or p['tries'] < 0:
            raise ValueError('Invalid player totals')
    lookup = dict(zip(keys,players))
    prior = sum(p['tries'] for p in players)/sum(p['games'] for p in players)
    assignments = {}
    for club,names in rosters['teams'].items():
        for name in names:
            key = normalise(name); key = ALIASES.get(key,key)
            assignments.setdefault(key,set()).add(TEAM_KEYS[club])
    results = {team:[] for team in TEAM_KEYS.values()}
    for key,teams in assignments.items():
        # Ambiguous squad membership and small samples are deliberately omitted.
        if len(teams) != 1 or key not in lookup: continue
        p = lookup[key]
        if p['games'] < MIN_GAMES: continue
        seed = int.from_bytes(hashlib.sha256(('nrl-tries-v1|2026|'+key).encode()).digest()[:8],'big')
        estimate = simulate_player(p['tries'],p['games'],prior,seed)
        team = next(iter(teams))
        results[team].append({**p,**estimate,'team':team})
    for rows in results.values(): rows.sort(key=lambda p:(-p['probability'],p['player']))
    return results, {'players':len(players),'checked':rosters['checked'],'source':rosters['source']}
