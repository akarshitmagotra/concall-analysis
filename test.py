import pandas as pd


df = pd.read_excel('./fin/MANORAMA.xlsx', sheet_name='Data Sheet', header=None)
for idx, row in df.iterrows():
    val = str(row.iloc[0]).strip()
    if val not in ['nan', '']:
        print(f'Row {idx}: {val}')


