"""Assemble the frozen evaluation without choosing a winner from its test scores."""
import csv,hashlib,json,re
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import research_data as rd
import experiment_runner as ex
import ensemble_search as ens

WORK=Path(__file__).resolve().parent.parent
OUT=(WORK.parents[2]/'Results/Model Research'/WORK.name if WORK.parent.name=='Research' and WORK.parent.parent.name=='Models'
     else WORK.parents[1]/'outputs/model-research-2026-11-16')
START='2026-11-17T00:18:49+00:00'

def metric_extended(p,y,seasons):
    stats=ex.metric(p,y);per={s:ex.metric(p[seasons==s],y[seasons==s]) for s in sorted(set(seasons))}
    stats.update(per_season=per,seasons_at_60=sum(v['accuracy']>=.6 for v in per.values()),
        worst_season_accuracy=min(v['accuracy'] for v in per.values()),best_season_accuracy=max(v['accuracy'] for v in per.values()))
    return stats

def paired_comparison(base,other,y,seasons):
    base_correct=base.argmax(axis=1)==y;other_correct=other.argmax(axis=1)==y
    differences=np.asarray([(other_correct[seasons==s].mean()-base_correct[seasons==s].mean()) for s in sorted(set(seasons))])
    draws=np.random.default_rng(42).integers(0,len(differences),size=(10000,len(differences)))
    bootstrap=differences[draws].mean(axis=1)
    return dict(accuracy_change_percentage_points=float(100*(other_correct.mean()-base_correct.mean())),
        extra_correct=int(other_correct.sum()-base_correct.sum()),
        approximate_season_cluster_95_interval_percentage_points=(100*np.quantile(bootstrap,[.025,.975])).tolist(),
        season_changes_percentage_points=(100*differences).tolist(),seasons=len(differences),resamples=10000,
        limitation='Exploratory interval conditional on fitted models and six previously inspected seasons. It does not resolve multiple experimentation or input-publication uncertainty.')

def label(config):
    if config['family']=='legacy' and config.get('params',{}).get('kind')=='frequency':return 'Frequency baseline'
    family={'legacy':'Original','logistic':'Logistic','direct':'Direct probabilities','cat':'CatBoost','hgb':'Boosted trees',
        'extra':'Extra trees','knn':'Nearest neighbours','lda':'Linear discriminant','mlp':'Neural network',
        'poisson':'Poisson goals','svc':'Support vector','dixon':'Dixon–Coles adjustment'}.get(config['family'],config['family'])
    inputs={'main':'ratings + form','compact':'ratings + form + rating contrasts','main_prior':'ratings + form + prior-season quality',
        'form_only':'form only','ratings':'ratings only','goal_strength730':'earlier-goals team strength',
        'xg_strength365':'earlier-xG team strength','market_only':'Bet365 implied probabilities',
        'market_log_ratings':'Bet365 probabilities + ratings'}.get(config['features'],config['features'].replace('_',' '))
    notes=[]
    if config.get('refit'):notes.append('yearly refit')
    if config.get('window'):notes.append('recent '+str(config['window'])+' seasons')
    if config.get('feature_k'):notes.append(str(config['feature_k'])+' selected features')
    return family+' — '+inputs+(' ('+', '.join(notes)+')' if notes else '')

def build():
    frozen=rd.read(WORK/'frozen_finalists.json');meta,data=rd.load()
    years=range(2020,2026);season_names=[f'{y}-{str(y+1)[-2:]}' for y in years]
    inputs={s:{} for s in season_names};model_records={};choices={}
    for model in frozen['models']:
        stage='evaluation_online' if model['monthly_fit'] else 'evaluation';folder=WORK/'runs'/stage/model['id']
        summary_path=folder/'summary.json'
        if not summary_path.exists():raise ValueError('Evaluation still running: '+model['id'])
        summary=rd.read(summary_path)
        if summary['status']!='complete':raise ValueError('Incomplete evaluation: '+model['id'])
        model_records[model['id']]=dict(config=model['config'],label=label(model['config']),monthly_fit=model['monthly_fit'],
            market_assisted=model['market_assisted'],no_fifa=model['no_fifa'],development_metrics=model['development_metrics'])
        if model['monthly_fit']:model_records[model['id']]['label']+=' (monthly refit)'
        for season in season_names:
            payload=dict(np.load(folder/(season+'.npz'),allow_pickle=False));inputs[season][model['id']]=payload
    indices=np.concatenate([next(iter(inputs[s].values()))['test_idx'] for s in season_names])
    y=data['y'][indices];seasons=np.asarray([g['season'] for g in (meta['games'][i] for i in indices)])
    predictions={key:np.concatenate([inputs[s][key]['test_prob'] for s in season_names]) for key in model_records}
    for entry in frozen['ensemble_rules']:
        rule=entry['rule'];key=entry['id'];ps=[];choices[key]={}
        for season in season_names:
            sample=next(iter(inputs[season].values()));p,choice=ens.apply(rule,inputs[season],data['y'][sample['val_idx']])
            ps.append(p);choices[key][season]=choice
        predictions[key]=np.concatenate(ps)
        model_records[key]=dict(label='Frozen '+rule['kind'].replace('_',' ')+' ensemble',rule=rule,
            market_assisted=False,no_fifa=all(model_records[k]['no_fifa'] for k in rule['models']),
            development_metrics=entry['pooled'])
    # An additional predefined policy selects among independent base candidates using only each prior validation year.
    independent=[m['id'] for m in frozen['models'] if not m['market_assisted']]
    picks=[];choices['validation_selected_base']={}
    for season in season_names:
        sample=next(iter(inputs[season].values()));yv=data['y'][sample['val_idx']]
        chosen=min(independent,key=lambda key:(-ex.metric(inputs[season][key]['val_prob'],yv)['accuracy'],ex.metric(inputs[season][key]['val_prob'],yv)['log_loss'],key))
        picks.append(inputs[season][chosen]['test_prob']);choices['validation_selected_base'][season]=chosen
    predictions['validation_selected_base']=np.concatenate(picks)
    model_records['validation_selected_base']=dict(label='Prior-validation-selected base model',market_assisted=False,no_fifa=False)
    metrics={key:metric_extended(p,y,seasons) for key,p in predictions.items()}
    primary=frozen['primary_strategy']['id']
    baseline=next(m['id'] for m in frozen['models'] if m['config']['family']=='legacy' and m['config']['features']=='main' and m['config']['params']['kind']=='logistic')
    # These descriptive rankings are explicitly after-the-fact, never substituted for the frozen primary strategy.
    best_independent=max((k for k in metrics if not model_records[k]['market_assisted']),key=lambda k:metrics[k]['accuracy'])
    best_no_fifa=max((k for k in metrics if model_records[k]['no_fifa']),key=lambda k:metrics[k]['accuracy'])
    development=[]
    for p in (WORK/'runs').glob('development*/*/summary.json'):
        row=rd.read(p);development.append(row)
    unique_trials={r['id']:r for r in development}
    unique_rules={}
    for p in WORK.glob('ensemble_development*.json'):
        for entry in rd.read(p)['results']:unique_rules[entry['id']]=entry
    report=dict(session_start_utc=START,report_generated_utc=ex.stamp(),frozen_at=frozen['frozen_at'],
        elapsed_minutes_at_report=(datetime.now(timezone.utc)-datetime.fromisoformat(START)).total_seconds()/60,
        target='More than 60% accuracy across all matches and all three outcomes, across several seasons.',
        target_reached=metrics[primary]['accuracy']>.6,primary_strategy=primary,baseline=baseline,
        evaluation_seasons=season_names,evaluation_matches=len(y),development_base_configurations=len(unique_trials),
        development_unique_ensemble_rules=len(unique_rules),final_base_candidates=len(frozen['models']),
        metrics=metrics,models=model_records,ensemble_choices=choices,
        primary_vs_baseline=paired_comparison(predictions[baseline],predictions[primary],y,seasons),
        descriptive_best_independent_after_scoring=best_independent,descriptive_best_no_fifa_after_scoring=best_no_fifa,
        historical_limit=frozen['historical_limit'],frozen_protocol_sha256=rd.sha(WORK/'frozen_finalists.json'),
        features_sha256=rd.sha(rd.CACHE/'features.npz'),auxiliary_feature_sha256=meta.get('auxiliary_hashes',{}),
        input_sha256=meta['manifest_sha256'],code_sha256={p.name:rd.sha(p) for p in (WORK/'code').glob('*.py')})
    robustness=WORK/'runs/robustness/xg_lag_results.json'
    if robustness.exists():report['xg_lag_sensitivity']=rd.read(robustness)
    ablation=WORK/'runs/robustness/no_fifa_results.json'
    if ablation.exists():report['no_fifa_ablation']=rd.read(ablation)
    timing=WORK/'session_timing.json'
    if timing.exists():report['session_timing']=rd.read(timing)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
    with (OUT/'predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);keys=list(predictions)
        writer.writerow(['fixture_id','season','date','home','away','actual']+[key+'_'+side for key in keys for side in ('home','draw','away')])
        for j,i in enumerate(indices):
            g=meta['games'][i];writer.writerow([g['id'],g['season'],g['date'],g['home'],g['away'],int(y[j])]+[float(v) for key in keys for v in predictions[key][j]])
    with (OUT/'model_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['model_id','label','market_assisted','no_fifa','accuracy','correct','matches','log_loss','brier','seasons_at_60'])
        for key,m in metrics.items():writer.writerow([key,model_records[key]['label'],model_records[key]['market_assisted'],model_records[key]['no_fifa'],m['accuracy'],m['correct'],m['matches'],m['log_loss'],m['brier'],m['seasons_at_60']])
    with (OUT/'season_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['season','model_id','accuracy','correct','matches','log_loss','draw_picks','draw_recall'])
        for key,m in metrics.items():
            for s,r in m['per_season'].items():writer.writerow([s,key,r['accuracy'],r['correct'],r['matches'],r['log_loss'],r['draw_picks'],r['draw_recall']])
    with (OUT/'experiment_ledger.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['id','stage','status','family','features','config_json','development_accuracy','development_log_loss','duration_seconds'])
        for key,r in unique_trials.items():writer.writerow([key,r['stage'],r['status'],r['config']['family'],r['config']['features'],json.dumps(r['config'],sort_keys=True),r.get('pooled',{}).get('accuracy'),r.get('pooled',{}).get('log_loss'),r['duration_seconds']])
    diagnostics=[]
    for key in (baseline,primary,best_no_fifa):
        p=predictions[key];top=p.max(axis=1);correct=p.argmax(axis=1)==y
        for low,high in [(.33,.4),(.4,.5),(.5,.6),(.6,.7),(.7,.8),(.8,1.00001)]:
            mask=(top>=low)&(top<high)
            diagnostics.append(dict(model_id=key,probability_low=low,probability_high=min(high,1.),matches=int(mask.sum()),
                mean_top_probability=float(top[mask].mean()) if mask.any() else None,accuracy=float(correct[mask].mean()) if mask.any() else None))
    (OUT/'probability_diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    write_readable(report)
    print(json.dumps(dict(primary=metrics[primary],baseline=metrics[baseline],comparison=report['primary_vs_baseline'],
        best_after_fact=(best_independent,metrics[best_independent]['accuracy']),best_no_fifa=(best_no_fifa,metrics[best_no_fifa]['accuracy'])),indent=2),flush=True)
    return report

def table(headers,rows):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows]

def write_readable(r):
    p=r['metrics'][r['primary_strategy']];b=r['metrics'][r['baseline']];change=r['primary_vs_baseline'];lo,hi=change['approximate_season_cluster_95_interval_percentage_points']
    seasons=[[s,f'{b["per_season"][s]["accuracy"]:.1%}',f'{p["per_season"][s]["accuracy"]:.1%}',f'{p["per_season"][s]["log_loss"]:.4f}'] for s in r['evaluation_seasons']]
    rows=[]
    ordered=sorted(r['metrics'],key=lambda k:(-r['metrics'][k]['accuracy'],r['metrics'][k]['log_loss']))
    for key in ordered:
        m=r['metrics'][key];model=r['models'][key]
        role='Frozen primary' if key==r['primary_strategy'] else 'Original control' if key==r['baseline'] else 'Market-assisted/reference' if model['market_assisted'] else 'No FIFA' if model['no_fifa'] else 'FIFA-based'
        rows.append([model['label'],role,f'{m["accuracy"]:.1%}',f'{m["log_loss"]:.4f}',f'{m["seasons_at_60"]}/6'])
    robust_rows=[]
    for key,value in r.get('xg_lag_sensitivity',{}).items():robust_rows.append([str(value['xg_lag_days'])+'-day xG availability buffer',f'{value["metrics"]["accuracy"]:.1%}',f'{value["metrics"]["log_loss"]:.4f}'])
    if 'no_fifa_ablation' in r:robust_rows.append(['FIFA removed from monthly component',f'{r["no_fifa_ablation"]["metrics"]["accuracy"]:.1%}',f'{r["no_fifa_ablation"]["metrics"]["log_loss"]:.4f}'])
    lines=['# Premier League model research session','',
        f'Completed {r["development_base_configurations"]} development model configurations and {r["development_unique_ensemble_rules"]:,} distinct ensemble rules. The frozen shortlist contains {r["final_base_candidates"]} base candidates.',
        f'Primary later-season evaluation: **{p["accuracy"]:.1%} accuracy** on **{p["matches"]:,} matches**, compared with **{b["accuracy"]:.1%}** for the original ratings + form logistic model on those exact matches.',
        f'60% target achieved by the development-selected strategy: **{"Yes" if r["target_reached"] else "No"}**.',
        f'The selected strategy reached {r["models"][r["primary_strategy"]]["development_metrics"]["accuracy"]:.1%} on the four development seasons, before evaluation. Development and evaluation scores describe different matches.','',
        '## Matched season comparison',*table(['Evaluation season','Original model accuracy','Frozen strategy accuracy','Frozen strategy log loss'],seasons),'',
        f'Paired accuracy change: {change["accuracy_change_percentage_points"]:+.2f} percentage points ({change["extra_correct"]:+d} correct matches). Approximate season-cluster 95% interval: [{lo:+.2f}, {hi:+.2f}] percentage points. This exploratory interval conditions on these fits and six already-inspected seasons.',
        'The earlier 54.2% figure covered eight seasons, including the easier 2018–19 season. The control above covers only the same six later evaluation seasons as the research strategy. This prevents a change in test years from being presented as a model improvement.','',
        '## What the selected strategy does',
        'It combines an xG-based attack/defence model with a monthly-updated logistic model using FIFA ratings, main form and previous-season team-quality priors. The mixture weight is chosen from five predefined weights using only the preceding validation season’s accuracy, with log loss as tie-break. It may choose one component alone.',
        'The xG strength model is recalculated at each month start using only earlier completed matches. The logistic component is refitted monthly on earlier months only. The standard first-three-team-games current-form blanks remain in place. Previous-season quality priors are separate inputs, not substituted into the form sheet.',
        'Home win, draw and away win are retained. Every model predicts every match. No low-confidence games, draws, difficult fixtures or losing seasons are removed.','',
        '## Full finalist results',*table(['Model','Role','Evaluation accuracy','Log loss','Seasons at 60%+'],rows),'',
        'This table is ordered after scoring for inspection. The frozen primary strategy was selected before these evaluation scores existed. The highest evaluation row is a descriptive hindsight result, not a replacement chosen after seeing the evaluation outcomes.',
        'The “Prior-validation-selected base model” policy chooses a base candidate using only the previous season’s predictive accuracy. It is an additional predefined comparison and is not the frozen primary.',
        'Market-assisted/reference rows use archived Bet365 pre-closing probabilities. Their exact capture times are unknown and may differ from the independent models’ day-start information cutoff. They are labelled separately and are not evidence of an independent forecasting edge.','',
        '## Robustness checks',*table(['Fixed sensitivity check','Accuracy','Log loss'],robust_rows),'',
        'These checks were specified after the primary comparison and are not used to replace it. The lag check assumes xG takes an additional one or seven days to become available before each monthly strength fit. A buffer tests sensitivity; it does not establish the archive’s true publication times. Removing FIFA keeps the monthly learner settings and mixture-selection rule fixed while removing the eight FIFA inputs.','',
        '## Experiments attempted',
        'Regularized logistic regression, histogram gradient boosting, CatBoost (including ordered boosting), extra trees, support-vector classifiers, nearest neighbours, linear discriminant models, neural networks, Poisson goal regressions, and a constrained Dixon–Coles-style low-score adjustment.',
        'Input and training experiments included rating differences and attack/defence matchups; venue-specific form; opponent-adjusted results; rest and league-only workload; past shots, shots on target and corners; historical xG; team identity; recent-only training; recency weights; stronger regularization; training-only feature selection; yearly refitting; monthly refitting; and league-wide recent home-advantage/outcome-rate context.',
        'Twenty-two complete Championship seasons were downloaded and validated to supply prior-season quality for promoted clubs. Current-season form remains withheld for each team’s first three games. The existing source datasets and earlier reports were not replaced.',
        'Convex probability mixtures, validation-weighted mixtures and validation-trained logistic stackers were explored on development matches. Every attempt is retained in the research code/run folders; experiment_ledger.csv summarises base configurations.','',
        '## Time and selection rules',
        'The user requested two hours. The session began at 2026-11-16 16:18:49 America/Los_Angeles. Exact UTC start, shortlist-freeze and completion times are recorded in evaluation.json and session_timing.json.',
        ('Actual elapsed wall-clock time: '+str(round(r['session_timing']['elapsed_minutes'],1))+' minutes. The requested 120-minute cutoff was exceeded.' if 'session_timing' in r else 'Session completion time has not yet been recorded.'),
        'Development seasons were 2016–17 through 2019–20. The shortlist and primary strategy were frozen before evaluation on 2020–21 through 2025–26. The standard frozen models train before the preceding validation season; yearly-refit candidates then refit using that completed validation season. Monthly candidates fit only on completed prior calendar months.',
        r['historical_limit'],
        'All imputers, scalers, model fits, team-strength fits and meta-model fits use only the information allowed by their recorded cutoff. Model-choice rules never use their own target season’s outcomes. No 2026–27 match enters the experiment.','',
        '## Rating and source limitations',
        'FIFA ratings still have no verified historical snapshot dates. The archive’s FIFA 20 Arsenal page lists January 2020 arrivals, so it cannot establish a single August 2019 roster snapshot. This does not date the exact numeric club rating or prove that the number changed. RATING_AUDIT.md retains the source links.',
        'No-FIFA controls avoid that particular rating issue. Archived xG and bookmaker quotes also lack verified publication/capture timestamps. Results-derived goal-strength features use only earlier scores, with a separate monthly cutoff audit. Rest/workload features cover league games, not every cup fixture.',
        'No real bets were placed, no deployment model was replaced, and no betting-profit criterion was used to choose models. Accuracy alone does not determine returns at particular odds.','',
        '## Files',
        'evaluation.json contains all full-precision metrics, fixed strategy, per-season results, paired comparisons and source/code hashes. predictions.csv stores all evaluated home/draw/away probabilities. model_summary.csv, season_results.csv and experiment_ledger.csv are readable numeric exports. probability_diagnostics.json describes all predictions by confidence bin without changing the headline denominator.',
        'The source code, frozen schedules, feature caches, historical inputs and saved fitted-model files are retained in Models/Research/2026-11-16/. The report is in Results/Model Research/2026-11-16/. Choose Start.command option 22 to reopen it.']
    (OUT/'READ_RESULTS.md').write_text('\n'.join(lines)+'\n')
    import html
    rendered=[];in_table=False
    for line in lines:
        if line.startswith('|'):
            if not line.replace('|','').replace('-','').strip():continue
            tag='td' if in_table else 'th'
            if not in_table:rendered.append('<div class="table"><table>');in_table=True
            rendered.append('<tr>'+''.join(f'<{tag}>{html.escape(v.strip())}</{tag}>' for v in line.strip('|').split('|'))+'</tr>');continue
        if in_table:rendered.append('</table></div>');in_table=False
        if not line:continue
        if line.startswith('## '):rendered.append('<h2>'+html.escape(line[3:])+'</h2>')
        elif line.startswith('# '):rendered.append('<h1>'+html.escape(line[2:])+'</h1>')
        else:rendered.append('<p>'+re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',html.escape(line))+'</p>')
    chart='<img src="accuracy_by_season.png" alt="Original and frozen strategy accuracy by evaluation season" style="width:100%;height:auto">'
    (OUT/'READ_RESULTS.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Premier League model research</title><style>body{font:16px/1.6 system-ui,sans-serif;color:#17324d;max-width:1250px;margin:36px auto;padding:0 24px}.table{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:24px 0}th,td{padding:10px;text-align:left;border-bottom:1px solid #d6dee8}th{background:#17324d;color:white}tr:nth-child(even){background:#eef4f8}p{max-width:105ch}h2{margin-top:34px}</style>'+''.join(rendered[:7])+chart+''.join(rendered[7:])+'</html>')

if __name__=='__main__':build()
