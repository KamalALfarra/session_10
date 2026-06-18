import numpy as np
import pandas as pd
from scipy import stats
WHO_URL = 'https://github.com/Priyankkoul/Life-Expectancy-WHO---Data-Analytics/blob/master/DATASET.csv?raw=true'
who = pd.read_csv(WHO_URL)
who.to_csv('data/raw/who.csv', index=False)

print("Shape:", who.shape)
# first_5_checks(who, "WHO")

df = pd.read_csv("data/raw/chess_games.csv")

df['white_win'] = (df['winner'] == "white").astype(int)

white_win_rate= df['white_win'].mean()

t_stat, p_value = stats.ttest_1samp(df['white_win'], 0.5)
print(t_stat, p_value)
