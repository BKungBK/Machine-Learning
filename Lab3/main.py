# ============================================================
# Lab 3: Logistic Regression and Perceptron
# ชื่อ: นายอัสนีย์ วงศ์สุวรรณ
# รหัส: 16740491002
# ============================================================

import pandas as pd
from sklearn.linear_model import LogisticRegression, Perceptron

# เส้นคั่นสำหรับแสดงผล
tui  = "=" * 63
line = "-" * 63


class WeatherPredictor:

    def __init__(self, filename):
        # โหลดไฟล์ CSV เข้ามาเป็น DataFrame
        self.df = pd.read_csv(filename)

        # ใช้ decode_map แปลงตัวเลขกลับเป็นชื่อผลลัพธ์ภาษาไทย
        self.decode_map = {0: 'ฝนไม่ตก', 1: 'ฝนตกเล็กน้อย', 2: 'ฝนตกหนัก'}

        # แปลง features เป็น one-hot encoding เพื่อให้โมเดลคำนวณได้
        self.X = pd.get_dummies(self.df[['cloud', 'temperature', 'humidity']], columns=['cloud', 'temperature', 'humidity'])

        # แปลง label ฝน → ตัวเลข 0, 1, 2
        self.y = self.df['rain'].map({'ฝนไม่ตก': 0, 'ฝนตกเล็กน้อย': 1, 'ฝนตกหนัก': 2})

        # สร้างโมเดลและ train ทันทีด้วย .fit()
        self.lr   = LogisticRegression(max_iter=1000, random_state=42).fit(self.X, self.y)
        self.perc = Perceptron(max_iter=1000, random_state=42).fit(self.X, self.y)

    def prepare_input(self, cloud, temperature, humidity):
        # สร้าง DataFrame จาก input แล้วแปลงเป็น one-hot
        test_df = pd.DataFrame([{'cloud': cloud, 'temperature': temperature, 'humidity': humidity}])
        X_test  = pd.get_dummies(test_df, columns=['cloud', 'temperature', 'humidity'])

        # reindex เพื่อให้ columns ตรงกับ training data (เติม 0 ถ้าไม่มี)
        return X_test.reindex(columns=self.X.columns, fill_value=0)

    def predict(self, cloud, temperature, humidity):
        # เตรียม input และแปลงเป็น list สำหรับแสดงผล
        X_test    = self.prepare_input(cloud, temperature, humidity)
        one_hot   = X_test.values[0].astype(int).tolist()

        # ทำนายผลด้วยทั้งสองโมเดล
        lr_pred   = self.lr.predict(X_test)[0]
        lr_proba  = self.lr.predict_proba(X_test)[0]  # ได้ความน่าจะเป็นทั้ง 3 class
        perc_pred = self.perc.predict(X_test)[0]
        d = self.decode_map

        # แสดงผลลัพธ์
        print(tui)
        print("         Logistic Regression vs Perceptron Comparison")
        print(tui)
        print(f"\nInput Features:\n  - เมฆ: {cloud}\n  - อากาศ: {temperature}\n  - ความชื้น: {humidity}")
        print(f"\nOne-Hot Encoded: {one_hot}\n")
        print(line)
        print("                    Logistic Regression")
        print(line)
        print(f"Probabilities:\n  P(ฝนไม่ตก)      = {lr_proba[0]:.6f}\n  P(ฝนตกเล็กน้อย) = {lr_proba[1]:.6f}\n  P(ฝนตกหนัก)     = {lr_proba[2]:.6f}")
        print(f"\nPrediction: {d[lr_pred]}\n")
        print(line)
        print("                        Perceptron")
        print(line)
        print(f"Prediction: {d[perc_pred]}\n")
        print(line)
        print("                        Comparison")
        print(line)
        print(f"Logistic Regression: {d[lr_pred]}\nPerceptron:          {d[perc_pred]}")
        print("Agreement:           " + ("✓ ทั้งสองโมเดลให้ผลลัพธ์ตรงกัน" if lr_pred == perc_pred else "✗ สองโมเดลให้ผลลัพธ์ต่างกัน"))
        print(tui + "\n")

        return lr_pred, perc_pred

    def summary(self, agreements, total):
        # คำนวณ accuracy บน training data
        lr_acc   = self.lr.score(self.X, self.y)
        perc_acc = self.perc.score(self.X, self.y)

        print(tui)
        print("                    Summary Report")
        print(tui)
        print(f"\nTraining Data: {len(self.df)} samples\nTest Cases: {total} samples")
        print(f"\nModel Performance on Training Data:")
        print(f"  - Logistic Regression Accuracy: {lr_acc:.6f}")
        print(f"  - Perceptron Accuracy:          {perc_acc:.6f}")
        print(f"\nAgreement on Test Cases:")
        print(f"  - Total Test Cases: {total}\n  - Agreements:       {agreements}\n  - Disagreements:    {total - agreements}\n  - Agreement Rate:   {agreements / total * 100:.2f}%")
        print("\n" + tui)


# ===== Main =====
predictor = WeatherPredictor('./data/weather_data.csv')

test_cases = [
    ('มาก',     'เย็น',   'มาก'),
    ('น้อย',    'ร้อน',   'น้อย'),
    ('ปานกลาง', 'อบอุ่น', 'ปานกลาง'),
    ('มาก',     'ร้อน',   'น้อย'),
    ('น้อย',    'เย็น',   'มาก'),
]

# วน loop ทำนายทุก test case แล้วนับจำนวนที่ทั้งสองโมเดลตรงกัน
agreements = sum(lr == perc for lr, perc in [predictor.predict(*t) for t in test_cases])
predictor.summary(agreements, len(test_cases))