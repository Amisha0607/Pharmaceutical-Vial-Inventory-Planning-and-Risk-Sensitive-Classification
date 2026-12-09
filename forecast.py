import numpy as np
import pandas as pd

AS_OF = pd.Timestamp('2026-12-08')
HORIZON = pd.Timestamp('2027-03-31')

def spread(total, days=7):
    q, r = divmod(int(total), days)
    return [q + int(i < r) for i in range(days)]

def build_planning_data(raw, data_dir, results_dir):
    records, backtest, weekly = [], [], []
    rng = np.random.default_rng(5522)
    
    for category, group in raw.groupby('category', sort=True):
        group = group.sort_values('week').set_index('week')
        history = group.demand
        
        for week, row in group.iterrows():
            for i, (d, s) in enumerate(zip(spread(row.demand), spread(row.stock))):
                day = week - pd.Timedelta(days=6-i)
                
                if day.year >= 2020:
                    records.append([day, category, 'observed', d, s, min(d,s), max(d-s,0), max(s-d,0)])
            
            if week.year == 2026:
                seasonal = history.loc[week-pd.Timedelta(weeks=52)]
                recent = history.loc[history.index < week].tail(4).mean()
                backtest.append([week, category, row.demand, seasonal, recent])
        
        recent = history.tail(4).mean()
        d2 = max(1, round(recent*(1+rng.normal(0,.12))*2/7))
        s2 = max(1, round(recent*rng.uniform(.65,1.45)*2/7))
        
        for i, (d,s) in enumerate(zip(spread(d2,2),spread(s2,2))):
            day = pd.Timestamp('2026-12-07') + pd.Timedelta(days=i)
            records.append([day,category,'observed',d,s,min(d,s),max(d-s,0),max(s-d,0)])
        
        for week in pd.date_range('2026-12-13','2027-04-04',freq='W-SUN'):
            reference = week-pd.Timedelta(weeks=52)
            
            assert reference <= history.index.max()
            forecast = int(history.loc[reference])
            weekly.append([week,category,reference,forecast])
            
            for i,d in enumerate(spread(forecast)):
                day = week-pd.Timedelta(days=6-i)
                
                if AS_OF < day <= HORIZON:
                    records.append([day,category,'forecast',d,None,None,None,None])
    
    daily = pd.DataFrame(records,columns=['date','category','status','demand','stock','fulfilled','unmet','excess'])
    daily['planned_shipments'] = daily.demand.where(daily.status.eq('forecast'))
    daily = daily.sort_values(['date','category'])
    
    assert not daily.duplicated(['date','category']).any()
    assert daily.loc[daily.status.eq('observed'),'date'].max() == AS_OF
    assert daily.loc[daily.status.eq('forecast'),'date'].min() == AS_OF+pd.Timedelta(days=1)
    assert daily.date.max() == HORIZON
    
    daily.to_csv(data_dir/'planning_daily.csv',index=False)
    
    pd.DataFrame(weekly,columns=['week','category','reference_week','forecast_demand']).to_csv(results_dir/'weekly_forecast.csv',index=False)
    
    bt = pd.DataFrame(backtest,columns=['week','category','actual','seasonal_naive','rolling_mean'])
    bt.to_csv(results_dir/'forecast_backtest.csv',index=False)
    metrics = []
    
    for method in ['seasonal_naive','rolling_mean']:
        error = (bt[method]-bt.actual).abs()
        metrics.append({'method':method,'n':len(bt),'mae':error.mean(),'wape':error.sum()/bt.actual.sum()})
    
    pd.DataFrame(metrics).to_csv(results_dir/'forecast_metrics.csv',index=False)
    
    print('\nDemand forecast backtest:\n',pd.DataFrame(metrics).to_string(index=False))
