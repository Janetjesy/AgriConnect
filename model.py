import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import pandas as pd , tensorflow as tf , numpy as np

df = pd.read_csv('C:\\Users\\USER-1\\Desktop\\tensorr\\Crop_recommendation.csv')
print(df.head())
print(df.tail())

print(df.dtypes)
print(df.info())

print(df.shape)

print(df.describe())



print(df.columns)



## FORMULATING QUESTIONS


