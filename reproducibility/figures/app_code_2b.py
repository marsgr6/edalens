import pandas as pd
import edalens as eda

df = eda.clean('https://raw.githubusercontent.com/marsgr6/r-scripts/a462dbb3142e6b215bf2f0393ffe056eacd39357/data/quito_pm25_wide.csv')
series = eda.ts.prepare(
    df,
    date='Date_time',
    variables=['BELISARIO_pm25'],
    freq='weekly',
    dayfirst=True,
)
eda.ts.plot(series, layout='overlay').figure('BELISARIO_pm25').show()
