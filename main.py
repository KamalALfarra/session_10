import kaggle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats
from scipy.stats import chi2_contingency

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

# Question one
print("\n\n\nstart of Question one\n")

chess = pd.read_csv("data/processed/chess_games.csv")
df = chess
# Full profile
print(df['turns'].describe())
# count  20058  |  mean 60.5  |  std 34.1
# min 1  |  25% 36  |  50% 55  |  75% 77  |  max 349
# Mean vs median
print(f"Mean:   {df['turns'].mean():.1f}")    # 60.5
print(f"Median: {df['turns'].median():.1f}")  # 55.0  ← lower → right-skewed
# IQR
q1 = df['turns'].quantile(0.25)  # 36.0
q3 = df['turns'].quantile(0.75)  # 77.0
print(f"IQR:    {q3 - q1:.1f}")               # 41.0
# Skewness
print(f"Skew:   {df['turns'].skew():.2f}")    # 1.02  → right-skewed
df['rating_diff'] = abs(df['white_rating']-df['black_rating'])
print(f"the rating {df['rating_diff'].describe()}")






# Question two
print("\n\n\nstart of Question two\n")

stat, p = stats.shapiro(df['turns'].sample(200, random_state=42))
print(f"p-value for turns: {p:.2f}")# P=0
stat, p = stats.shapiro(df['rating_diff'].sample(200, random_state=42))
print(f"p-value for rating: {p:.2f}") # P=0

df['turns_sqrt'] = np.sqrt(df['turns'])
print(f"Original skew for the turns: {df['turns'].skew():.2f}") # 0.9
print(f"sqrt skew for the turns: {df['turns_sqrt'].skew():.2f}") # -0.06 → much more normal

df['rating_diff_sqrt'] = np.sqrt(df['rating_diff'])
print(f"Original skew for rating: {df['rating_diff'].skew():.2f}") # 1.95
print(f"sqrt skew for rating: {df['rating_diff_sqrt'].skew():.2f}") # 0.62 → much more normal






#Question three
print("\n\n\nstart of Question three\n")

# Correlation matrix — all numeric columns
who = pd.read_csv("data/raw/who.csv")
df = who
num_cols = ['Life expectancy ', 'Alcohol', 'Schooling','GDP','Income composition of resources']
corr = df[num_cols].corr(method='pearson').round(3)
print(corr)
# Schooling ↔ Life expectancy = 0.752 ← shows Strong coloration
# Life expectancy ↔ Income composition = 0.725
# Schooling ↔ Income composition = 0.800 (very strong) Meaning that income composition could be the confounder






#Question four
print("\n\n\nstart of Question four\n")

df = chess
df['white_win'] = (df['winner'] == 'White').astype(int)
df['win_label'] = df['white_win'].map({1: 'Win', 0: 'Not Win'})
df['rating_group'] = pd.cut(
    df['white_rating'],
    bins=[0, 1200, 1800, 3000],
    labels=['Low', 'Medium', 'High']
)
table = pd.crosstab(df['rating_group'], df['win_label'])
chi2, p, dof, expected = chi2_contingency(table)
print(f"chi2 value: {chi2:.3f} and p-value: {p:.3f}") # chi2 value: 233.761 and p-value: 0.000
n = table.sum().sum()
phi2 = chi2 / n
r, k = table.shape
cramers_v = np.sqrt(phi2 / min(r-1, k-1))
print(f"cramers value: {cramers_v:.3f}") # the value is 0.108 which mean it has small effect.







#Question five
print("\n\n\nstart of Question five\n")
rated = df[df.rated == True]['turns']

unrated = df[df.rated == False]['turns']

def parametric_ci(data, confidence=0.95)-> tuple:
    n = len(data)
    mean = data.mean()

    se = stats.sem(data)

    margin = se * stats.t.ppf(
        (1 + confidence) / 2,
        n - 1
    )

    return mean - margin, mean + margin
print("Rated parametric:")
print(parametric_ci(rated)) # 61.44-62.48

print("Unrated parametric:") # 53.26-55.28
print(parametric_ci(unrated))
def bootstrap_ci(data, n_boot=1000, confidence=0.95)-> tuple:

    means = []

    for i in range(n_boot):

        sample = np.random.choice(
            data,
            size=len(data),
            replace=True
        )

        means.append(sample.mean())

    lower = np.percentile(
        means,
        2.5
    )

    upper = np.percentile(
        means,
        97.5
    )

    return lower, upper
print("Rated bootstrap:") # 61.44-62.48
print(bootstrap_ci(rated.values))


print("Unrated bootstrap:") # 53.24-55.24
print(bootstrap_ci(unrated.values))

