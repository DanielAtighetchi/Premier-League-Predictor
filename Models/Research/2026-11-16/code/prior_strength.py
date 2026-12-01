"""Previous-season team-quality priors, including promoted Championship clubs."""
import csv,io,json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import research_data as rd

def make():
    meta,data=rd.load();games=meta['games'];records=defaultdict(list);manifest=[]
    aliases={**rd.read(rd.PROJECT/'Data/FIFA Ratings/premier_league_fifa_ratings.json')['team_name_aliases'],**rd.ALIASES}
    for g in games:
        for side,other in [('home','away'),('away','home')]:
            gf,ga=g[side+'_goals'],g[other+'_goals']
            records[(g['season'],g[side])].append(dict(date=g['date'],league='PL',gf=gf,ga=ga,points=3 if gf>ga else 1 if gf==ga else 0))
    for path in sorted((rd.HERE.parent/'sources/championship').glob('*.csv')):
        raw=path.read_bytes()
        try:text=raw.decode('utf-8-sig')
        except UnicodeDecodeError:text=raw.decode('cp1252')
        matches=0
        for r in csv.DictReader(io.StringIO(text)):
            if not r.get('HomeTeam') or r.get('FTHG') in (None,''):continue
            for fmt in ('%d/%m/%Y','%d/%m/%y'):
                try:day=datetime.strptime(r['Date'],fmt).date().isoformat();break
                except ValueError:pass
            else:raise ValueError('Unrecognized Championship date')
            h,a=aliases.get(r['HomeTeam'],r['HomeTeam']),aliases.get(r['AwayTeam'],r['AwayTeam'])
            hg,ag=int(r['FTHG']),int(r['FTAG'])
            for team,gf,ga in [(h,hg,ag),(a,ag,hg)]:
                records[(path.stem,team)].append(dict(date=day,league='Championship',gf=gf,ga=ga,points=3 if gf>ga else 1 if gf==ga else 0))
            matches+=1
        if matches!=552:raise ValueError(f'Championship season {path.stem} has {matches} matches, expected 552')
        year=int(path.stem[:4]);code=str(year)[-2:]+str(year+1)[-2:]
        manifest.append(dict(season=path.stem,matches=matches,sha256=rd.sha(path),source_url=f'https://www.football-data.co.uk/mmz4281/{code}/E1.csv'))
    names=[];values=[];audit=[]
    for g in games:
        previous_year=int(g['season'][:4])-1;s=f'{previous_year}-{str(previous_year+1)[-2:]}'
        row=[];row_names=[]
        for side in ('home','away'):
            history=records.get((s,g[side]),[])
            if any(h['date']>=g['date'] for h in history):raise ValueError('Previous-season input crosses the target cutoff')
            leagues={h['league'] for h in history}
            if len(leagues)>1:raise ValueError('Team appears in two divisions in the same season')
            league=next(iter(leagues),'Unknown');n=len(history)
            fields=[float(league=='Championship'),float(n==0),n,
                np.mean([r['points'] for r in history]) if n else np.nan,
                np.mean([r['gf'] for r in history]) if n else np.nan,
                np.mean([r['ga'] for r in history]) if n else np.nan,
                np.mean([r['gf']-r['ga'] for r in history]) if n else np.nan]
            row.extend(fields);row_names.extend(side+'_prior_'+k for k in ('championship','missing','games','ppg','gf','ga','gd'))
            if g['date']==min(x['date'] for x in games if x['season']==g['season']):
                audit.append(dict(season=g['season'],team=g[side],previous_season=s,league=league,games=n,last_source_date=max((h['date'] for h in history),default=None),first_target_date=g['date']))
        values.append(row);names=row_names
    values=np.asarray(values);arrays={'prior_quality':values};schemas={'prior_quality':names}
    for base in ('ratings','main','rich','results','goal_strength365','xg_strength365'):
        arrays[base+'_prior']=np.column_stack([data[base],values]);schemas[base+'_prior']=meta['feature_names'][base]+names
    np.savez_compressed(rd.CACHE/'prior_quality.npz',**arrays)
    (rd.CACHE/'prior_quality_metadata.json').write_text(json.dumps(dict(feature_names=schemas,source_manifest=manifest,audit=audit,
        description='Complete prior-season PL or Championship results, known before the target season. Additional long-term team-quality priors; existing first-three-game current-form blanks are unchanged.',source_code_sha256=rd.sha(Path(__file__))),indent=2)+'\n')
    print('Prior quality matrices built from',len(manifest),'complete Championship seasons',flush=True)

if __name__=='__main__':make()
