from core import *
def run():
    summary=pd.read_csv(O/'metrics/summary.csv',float_precision='round_trip')
    models=['M1','M2','M3','M4','M8','FINAL_HYBRID']
    main=summary[(summary.catalog=='common')&summary.model.isin(models)].copy()
    main['accuracy_source']='preserved-protocol test evaluation'
    main['exposure_source']='preserved-protocol test evaluation'
    r=pd.read_csv(O/'metrics/random_analytical_and_monte_carlo.csv',float_precision='round_trip')
    repetitions=pd.read_csv(O/'metrics/random_test_repetitions.csv',float_precision='round_trip')
    rows=[]
    for k in KS:
        row={'catalog':'common','model':'RANDOM_ANALYTICAL','k':k,'accuracy_source':'exact analytical expectation','exposure_source':'100-repetition Monte Carlo means per split'}
        for metric in ['precision','recall','hit_rate','ndcg']:
            x=r[(r.stage=='test')&(r.k==k)&(r.metric==metric)].analytical_expectation
            row[metric+'_mean']=x.mean();row[metric+'_std']=x.std(ddof=1)
        for metric in ['catalog_coverage','avg_popularity','long_tail_proportion','inter_user_jaccard_distance','completion','slot_fill']:
            x=repetitions[repetitions.k==k].groupby('seed')[metric].mean()
            row[metric+'_mean']=x.mean();row[metric+'_std']=x.std(ddof=1)
        row['runtime_seconds_mean']=np.nan;row['runtime_seconds_std']=np.nan
        rows.append(row)
    main=pd.concat([pd.DataFrame(rows),main],ignore_index=True)
    main['order']=main.model.map({m:j for j,m in enumerate(['RANDOM_ANALYTICAL']+models)})
    main=main.sort_values(['k','order']).drop(columns='order')
    main.to_csv(O/'metrics/main_model_comparison.csv',index=False,float_format='%.17g')
    display=[]
    for r in main.itertuples():
        display.append({'Model':r.model,'K':r.k,'NDCG':f'{r.ndcg_mean:.6f} ± {r.ndcg_std:.6f}',
          'Recall':f'{r.recall_mean:.6f} ± {r.recall_std:.6f}','Coverage':f'{100*r.catalog_coverage_mean:.2f}%',
          'Mean degree':f'{r.avg_popularity_mean:.1f}','Evidence':r.accuracy_source})
    text='# Compact current comparison\n\nFour original families, one final validation-selected hybrid, and exact random reference. Means ± sample SD across the five original splits. For random, accuracy is analytical; exposure uses the mean of 100 repetitions per split. Runtime for random is left unavailable rather than fabricated.\n\n'+pd.DataFrame(display).to_markdown(index=False)+'\n'
    (O/'reports/main_model_comparison.md').write_text(text,encoding='utf-8')
    print('Compact current comparison:',len(main),'rows')
if __name__=='__main__':run()
