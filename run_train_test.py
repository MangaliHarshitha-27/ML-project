import os
import pandas as pd
import traceback
from Train_Model import train
import pickle

os.chdir(os.path.dirname(__file__))

try:
    df = pd.read_csv('used_cars.csv')
    print('Loaded used_cars.csv rows:', len(df))
    scores, best_model_name = train(df)
    print('Scores:', scores)
    print('Best model:', best_model_name)

    with open('model.pkl','rb') as f:
        model = pickle.load(f)

    # prepare first row input
    row = df.iloc[0]
    brand_code = df['brand'].astype('category').cat.codes[df['brand'] == row['brand']].iloc[0]
    fuel_code = df['fuel_type'].astype('category').cat.codes[df['fuel_type'] == row['fuel_type']].iloc[0]
    year = int(row['year'])
    km = float(row['km_ldriven'])

    input_data = [[brand_code, year, km, fuel_code]]
    pred = model.predict(input_data)[0]
    print('Prediction for first row: ', pred)
except Exception:
    traceback.print_exc()
