# ============================================================
# Lab 2: Naive Bayes Classification
# ชื่อ: นายอัสนีย์ วงศ์สุวรรณ
# รหัส: 16740491002
# ============================================================

import pandas as pd

CLASS_ORDER = ['ฝนไม่ตก', 'ฝนตกเล็กน้อย', 'ฝนตกหนัก']

class NaiveBayes:

    def __init__(self, alpha=1):
        self.alpha = alpha

    def fit(self, df, target='rain'):
        self.df           = df
        self.target       = target
        self.features     = df.columns.drop(target)
        self.classes      = [c for c in CLASS_ORDER if c in df[target].unique()]
        self.class_counts = df[target].value_counts()

    def _likelihood(self, subset, feature, value):
        count = (subset[feature] == value).sum()
        k     = self.df[feature].nunique()
        n     = len(subset)
        return (count + self.alpha) / (n + self.alpha * k)

    def _prior(self, cls):
        return self.class_counts[cls] / len(self.df)

    def predict(self, x):
        mle_probs = {}
        map_probs = {}
        priors    = {}

        for cls in self.classes:
            subset = self.df[self.df[self.target] == cls]

            likelihood = 1.0
            for feature in self.features:
                likelihood *= self._likelihood(subset, feature, x[feature])

            prior          = self._prior(cls)
            priors[cls]    = round(prior, 6)
            mle_probs[cls] = round(likelihood, 6)
            map_probs[cls] = round(likelihood * prior, 6)

        mle_best = max(mle_probs, key=mle_probs.get)
        map_best = max(map_probs, key=map_probs.get)
        return mle_best, mle_probs, map_best, map_probs, priors


def get_input(label, valid_values):
    """รับ input จากผู้ใช้ พร้อม validate ค่า"""
    while True:
        val = input(f"{label}: ").strip()
        if val in valid_values:
            return val
        print(f"ค่าที่รับได้: {', '.join(valid_values)}")


def print_result(x, feature_labels, mle_best, mle_probs, map_best, map_probs, priors):
    SEP = "=" * 47
    DIV = "-" * 47

    mle_w   = max(len(f"P(X|{c})") for c in mle_probs)
    map_w   = max(len(f"P(X|{c}) × P({c})") for c in map_probs)
    prior_w = max(len(f"P({c})") for c in priors)

    print(SEP)
    print("Naive Bayes Weather Prediction".center(47))
    print(SEP)
    print("Input Features:")
    for label, val in zip(feature_labels, x.values()):
        print(f"  - {label}: {val}")

    print(DIV)
    print("Maximum Likelihood Estimation (MLE)")
    print(DIV)
    for cls, prob in mle_probs.items():
        print(f"{'P(X|' + cls + ')':{mle_w}} = {prob:.6f}")

    print(f"\nMLE Prediction: {mle_best}")

    print(DIV)
    print("Maximum A Posteriori (MAP)")
    print(DIV)
    for cls, prob in priors.items():
        print(f"{'P(' + cls + ')':{prior_w}} = {prob:.6f}")

    print()
    for cls, prob in map_probs.items():
        print(f"{'P(X|' + cls + ') × P(' + cls + ')':{map_w}} = {prob:.6f}")

    print(f"\nMAP Prediction: {map_best}")
    print(SEP)


# ============================================================
# โหลดข้อมูลและรัน
# ============================================================

df = pd.read_csv("./data/weather_data.csv").drop(columns=['id'])

nb = NaiveBayes(alpha=1)
nb.fit(df, target='rain')

# ค่าที่รับได้ของแต่ละ feature
valid = {
    'cloud':       df['cloud'].unique().tolist(),
    'temperature': df['temperature'].unique().tolist(),
    'humidity':    df['humidity'].unique().tolist(),
}

feature_labels = ['เมฆ', 'อากาศ', 'ความชื้น']
feature_keys   = ['cloud', 'temperature', 'humidity']

print("=" * 47)
print("กรุณากรอกข้อมูลสภาพอากาศ")
print("=" * 47)

x = {}
for label, key in zip(feature_labels, feature_keys):
    x[key] = get_input(label, valid[key])

print()

mle_best, mle_probs, map_best, map_probs, priors = nb.predict(x)
print_result(x, feature_labels, mle_best, mle_probs, map_best, map_probs, priors)