"""Daily electricity consumption per client from the public UCI file.

The input is ElectricityLoadDiagrams20112014 (https://doi.org/10.24432/C58C86): one column per client, readings in kW for
every 15-minute interval, each timestamp marking the end of its interval. Each reading is assigned to the day that contains
its interval (timestamp minus one minute, so a midnight reading belongs to the previous day), and daily kWh is the sum of the
readings times 0.25.

Usage: python scripts/build_daily_load.py <electricityloaddiagrams20112014.zip or LD2011_2014.txt> <output daily_kwh.csv>
"""
import os
import sys
import zipfile
import pandas as pd

src, out = sys.argv[1:3]
if src.endswith('.zip'):
    handle = zipfile.ZipFile(src).open('LD2011_2014.txt')
else:
    handle = open(src, 'rb')
parts = []
for chunk in pd.read_csv(handle, sep=';', decimal=',', index_col=0, chunksize=20000):
    chunk.index = pd.to_datetime(chunk.index)
    day = (chunk.index - pd.Timedelta(minutes=1)).date
    parts.append(chunk.groupby(day).sum())
daily = pd.concat(parts).groupby(level=0).sum() * 0.25
daily.index.name = 'day'
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
daily.to_csv(out)
print(f'{daily.shape[1]} clients, {daily.shape[0]} days, {daily.index.min()} to {daily.index.max()}: {out}')
