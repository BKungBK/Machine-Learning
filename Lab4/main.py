# ============================================================
# Lab 4: Decision Tree Classification
# ชื่อ: นายอัสนีย์ วงศ์สุวรรณ
# รหัส: 16740491002
# ============================================================

import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'TH Sarabun New'  # รองรับภาษาไทย (ถ้ามี font)

from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.preprocessing import LabelEncoder


# ============================================================
# CLASS: DecisionTreeWeatherClassifier
# หน้าที่: จัดการทั้งหมดตั้งแต่โหลดข้อมูล → เทรนโมเดล → ทำนาย
# ============================================================
class DecisionTreeWeatherClassifier:

    def __init__(self):
        self.label_encoders = {}
        self.target_encoder = LabelEncoder()
        self.dt_entropy = None
        self.dt_gini = None
        self.feature_names = ['cloud', 'temperature', 'humidity']
        self.class_names = []

    # ----------------------------------------------------------
    # FUNCTION: load_and_preprocess_data
    # หน้าที่: อ่าน CSV → แปลง categorical เป็น number
    # ----------------------------------------------------------
    def load_and_preprocess_data(self, filename):
        # อ่านไฟล์ CSV เข้ามาเป็น DataFrame
        df = pd.read_csv(filename)

        # แยก feature (X) และ target (y) ออกจากกัน
        X_raw = df[self.feature_names]
        y_raw = df['rain']

        # วนแปลงแต่ละ feature column จาก text → เลข
        # เช่น cloud: มาก=2, น้อย=1, ปานกลาง=0 (ขึ้นอยู่กับ LabelEncoder)
        X_encoded = pd.DataFrame()
        for col in self.feature_names:
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_raw[col])
            self.label_encoders[col] = le  # เก็บ encoder ไว้ใช้ตอน predict

        # แปลง target label → เลข
        # เช่น ฝนไม่ตก=0, ฝนตกเล็กน้อย=1, ฝนตกหนัก=2
        y_encoded = self.target_encoder.fit_transform(y_raw)

        # เก็บชื่อ class ไว้ใช้แสดงผล
        self.class_names = list(self.target_encoder.classes_)

        return X_encoded.values, y_encoded

    # ----------------------------------------------------------
    # FUNCTION: calculate_entropy
    # หน้าที่: คำนวณ H(S) = -Σ pᵢ × log₂(pᵢ)
    # ----------------------------------------------------------
    def calculate_entropy(self, y):
        # นับจำนวนข้อมูลทั้งหมด
        n = len(y)
        if n == 0:
            return 0.0

        # หาค่า unique class และนับจำนวนแต่ละ class
        _, counts = np.unique(y, return_counts=True)

        entropy = 0.0
        for count in counts:
            p = count / n  # สัดส่วนของ class นั้น
            if p > 0:
                # บวกสะสมทีละ class: -pᵢ × log₂(pᵢ)
                entropy -= p * math.log2(p)

        return round(entropy, 6)

    # ----------------------------------------------------------
    # FUNCTION: calculate_information_gain
    # หน้าที่: คำนวณ IG(S, A) = H(S) - Σ (|Sᵥ|/|S|) × H(Sᵥ)
    # ----------------------------------------------------------
    def calculate_information_gain(self, X, y, feature_idx):
        n = len(y)

        # คำนวณ Entropy ของ dataset ทั้งหมดก่อน (Root)
        root_entropy = self.calculate_entropy(y)

        # ดึงค่า feature column ที่ต้องการ
        feature_values = X[:, feature_idx]

        # หาค่า unique ของ feature นี้ เช่น cloud = [มาก, ปานกลาง, น้อย]
        unique_values = np.unique(feature_values)

        # คำนวณ Entropy หลังแบ่งข้อมูลตาม feature นี้ (Weighted Entropy)
        weighted_entropy = 0.0
        for val in unique_values:
            # กรองข้อมูลเฉพาะแถวที่ feature = val
            subset_y = y[feature_values == val]
            weight = len(subset_y) / n  # น้ำหนัก = สัดส่วนของกลุ่มย่อย
            weighted_entropy += weight * self.calculate_entropy(subset_y)

        # IG = Entropy รวม - Weighted Entropy หลังแบ่ง
        information_gain = root_entropy - weighted_entropy

        return round(information_gain, 6)

    # ----------------------------------------------------------
    # FUNCTION: calculate_gini
    # หน้าที่: คำนวณ Gini(S) = 1 - Σ pᵢ²
    # ----------------------------------------------------------
    def calculate_gini(self, y):
        n = len(y)
        if n == 0:
            return 0.0

        _, counts = np.unique(y, return_counts=True)

        # คำนวณ Σ pᵢ²
        sum_sq = sum((count / n) ** 2 for count in counts)

        return round(1 - sum_sq, 6)

    # ----------------------------------------------------------
    # FUNCTION: fit
    # หน้าที่: เทรนโมเดล Decision Tree 2 แบบ (entropy + gini)
    # ----------------------------------------------------------
    def fit(self, X, y):
        # สร้างโมเดลแบบที่ 1: ใช้ Information Gain (Entropy)
        self.dt_entropy = DecisionTreeClassifier(criterion='entropy', random_state=42)
        self.dt_entropy.fit(X, y)

        # สร้างโมเดลแบบที่ 2: ใช้ Gini Index
        self.dt_gini = DecisionTreeClassifier(criterion='gini', random_state=42)
        self.dt_gini.fit(X, y)

    # ----------------------------------------------------------
    # FUNCTION: predict
    # หน้าที่: แปลง input dict → encoded → ทำนาย class + probability
    # ----------------------------------------------------------
    def predict(self, features, criterion='entropy'):
        # เลือกโมเดลตาม criterion ที่ระบุ
        model = self.dt_entropy if criterion == 'entropy' else self.dt_gini

        # แปลง input dict → array ตาม feature_names order
        encoded = []
        for col in self.feature_names:
            le = self.label_encoders[col]
            encoded.append(le.transform([features[col]])[0])

        # reshape เป็น 2D array (1 แถว, 3 คอลัมน์)
        X_input = np.array(encoded).reshape(1, -1)

        # ทำนาย class (ได้เป็น encoded ต้องแปลงกลับ)
        pred_encoded = model.predict(X_input)[0]
        predicted_class = self.target_encoder.inverse_transform([pred_encoded])[0]

        # ดึงความน่าจะเป็นของแต่ละ class
        probabilities = model.predict_proba(X_input)[0]

        return predicted_class, probabilities

    # ----------------------------------------------------------
    # FUNCTION: get_decision_path
    # หน้าที่: ดึง path ที่ต้นไม้ตัดสินใจ (node ไหน → ไปทางไหน)
    # ----------------------------------------------------------
    def get_decision_path(self, features, criterion='entropy'):
        model = self.dt_entropy if criterion == 'entropy' else self.dt_gini
        tree = model.tree_

        # encode input
        encoded = []
        for col in self.feature_names:
            le = self.label_encoders[col]
            encoded.append(le.transform([features[col]])[0])
        X_input = np.array(encoded).reshape(1, -1)

        # ใช้ decision_path เพื่อดูว่าผ่าน node ไหนบ้าง
        node_indicator = model.decision_path(X_input)
        node_ids = node_indicator.indices  # list ของ node ที่ผ่าน

        path_parts = []
        for node_id in node_ids:
            # ถ้าเป็น leaf node → แสดงผลลัพธ์
            if tree.children_left[node_id] == tree.children_right[node_id]:
                pred_class_idx = np.argmax(tree.value[node_id])
                pred_class = self.target_encoder.inverse_transform([pred_class_idx])[0]
                path_parts.append(pred_class)
            else:
                # ถ้าเป็น internal node → แสดงชื่อ feature และค่าที่ใช้แบ่ง
                feature_idx = tree.feature[node_id]
                feature_name = self.feature_names[feature_idx]
                threshold = tree.threshold[node_id]
                val = encoded[feature_idx]

                # แปลงค่า encoded กลับเป็นชื่อภาษาไทย แล้วเพิ่มเฉพาะ feature ที่ยังไม่เคยแสดง
                original_val = features[feature_name]
                entry = f"{feature_name} = {original_val}"
                if entry not in path_parts:
                    path_parts.append(entry)

        return " → ".join(path_parts)

    # ----------------------------------------------------------
    # FUNCTION: get_feature_importance
    # หน้าที่: ดึงค่า Feature Importance จากโมเดล
    # ----------------------------------------------------------
    def get_feature_importance(self, criterion='entropy'):
        model = self.dt_entropy if criterion == 'entropy' else self.dt_gini

        # zip ชื่อ feature เข้ากับ importance score
        importance_dict = {}
        for name, score in zip(self.feature_names, model.feature_importances_):
            importance_dict[name] = round(score, 6)

        return importance_dict

    # ----------------------------------------------------------
    # FUNCTION: print_tree_rules
    # หน้าที่: แสดง Decision Tree เป็น text (โครงสร้างต้นไม้)
    # ----------------------------------------------------------
    def print_tree_rules(self, criterion='entropy'):
        model = self.dt_entropy if criterion == 'entropy' else self.dt_gini

        # export_text จาก sklearn แสดงต้นไม้เป็น text
        rules = export_text(
            model,
            feature_names=self.feature_names
        )
        print(rules)


# ============================================================
# FUNCTION: print_manual_entropy_section
# หน้าที่: แสดงการคำนวณ Entropy และ IG ด้วยมือสำหรับ Test Case 1
# ============================================================
def print_manual_entropy_section(classifier, X, y):
    print("-" * 47)
    print("Manual Entropy Calculation (Root Node)")
    print("-" * 47)

    # นับจำนวนแต่ละ class
    n = len(y)
    unique_classes, counts = np.unique(y, return_counts=True)

    print("การกระจายของ Class:")
    proportions = {}
    for cls_encoded, count in zip(unique_classes, counts):
        cls_name = classifier.target_encoder.inverse_transform([cls_encoded])[0]
        p = count / n
        proportions[cls_encoded] = p
        print(f"  - {cls_name}: {count}/{n} = {p:.6f}")

    # แสดงสูตรการคำนวณ Entropy
    root_entropy = classifier.calculate_entropy(y)
    p_list = [f"{p:.1f}×log₂({p:.1f})" for p in proportions.values()]
    print(f"\nH(S) = -" + " - ".join(p_list))
    print(f"H(S) = {root_entropy:.6f}")

    print()
    print("-" * 47)
    print("Information Gain for Each Feature")
    print("-" * 47)

    # คำนวณ IG ของแต่ละ feature และหาตัวที่ดีที่สุด
    ig_scores = {}
    for i, feature in enumerate(classifier.feature_names):
        ig = classifier.calculate_information_gain(X, y, i)
        ig_scores[feature] = ig
        print(f"IG(S, {feature.capitalize():<12}) = {ig:.6f}")

    best_feature = max(ig_scores, key=ig_scores.get)
    print(f"\nBest Feature to Split: {best_feature.capitalize()} (IG = {ig_scores[best_feature]:.6f})")


# ============================================================
# FUNCTION: print_test_case
# หน้าที่: แสดงผลการทำนาย 1 test case ตาม format ที่โจทย์กำหนด
# ============================================================
def print_test_case(classifier, X, y, test, case_num, show_manual=False):
    print("=" * 47)
    print("       Decision Tree Weather Prediction")
    print("=" * 47)
    print("\nInput Features:")
    print(f"  - เมฆ: {test['cloud']}")
    print(f"  - อากาศ: {test['temperature']}")
    print(f"  - ความชื้น: {test['humidity']}")
    print()

    # แสดง manual entropy เฉพาะ Test Case 1 ตามที่โจทย์กำหนด
    if show_manual:
        print_manual_entropy_section(classifier, X, y)
        print()

    # แสดงผลทำนายแบบ Entropy
    print("-" * 47)
    print("Decision Tree Prediction (Entropy)")
    print("-" * 47)
    path_entropy = classifier.get_decision_path(test, 'entropy')
    pred_entropy, prob_entropy = classifier.predict(test, 'entropy')
    print(f"Decision Path:")
    print(f"  {path_entropy}")
    print(f"\nPrediction: {pred_entropy}")
    prob_fmt = "[" + ", ".join([f"{p:.3f}" for p in prob_entropy]) + "]"
    print(f"Probability: {prob_fmt}")
    print()

    # แสดงผลทำนายแบบ Gini
    print("-" * 47)
    print("Decision Tree Prediction (Gini)")
    print("-" * 47)
    path_gini = classifier.get_decision_path(test, 'gini')
    pred_gini, prob_gini = classifier.predict(test, 'gini')
    print(f"Decision Path:")
    print(f"  {path_gini}")
    print(f"\nPrediction: {pred_gini}")
    prob_fmt = "[" + ", ".join([f"{p:.3f}" for p in prob_gini]) + "]"
    print(f"Probability: {prob_fmt}")
    print("=" * 47)
    print()


# ============================================================
# MAIN
# ============================================================
def main():
    # สร้าง classifier instance
    classifier = DecisionTreeWeatherClassifier()

    # โหลดและแปลงข้อมูลจาก CSV
    X, y = classifier.load_and_preprocess_data('./data/weather_data.csv')

    # เทรนโมเดล Decision Tree ทั้ง 2 แบบ
    classifier.fit(X, y)

    # ----------------------------------------------------------
    # Test Cases ทั้ง 5 รายการ
    # ----------------------------------------------------------
    test_cases = [
        {'cloud': 'มาก',     'temperature': 'เย็น',   'humidity': 'มาก'},
        {'cloud': 'น้อย',    'temperature': 'ร้อน',   'humidity': 'น้อย'},
        {'cloud': 'ปานกลาง', 'temperature': 'อบอุ่น', 'humidity': 'ปานกลาง'},
        {'cloud': 'มาก',     'temperature': 'ร้อน',   'humidity': 'น้อย'},
        {'cloud': 'น้อย',    'temperature': 'เย็น',   'humidity': 'มาก'},
    ]

    for i, test in enumerate(test_cases, 1):
        # Test Case 1 แสดงการคำนวณ manual entropy ด้วย
        print_test_case(classifier, X, y, test, i, show_manual=(i == 1))

    # ----------------------------------------------------------
    # Visualize Decision Tree → save เป็น PNG
    # ----------------------------------------------------------
    for criterion, filename in [('entropy', 'decision_tree_entropy'), ('gini', 'decision_tree_gini')]:
        model = classifier.dt_entropy if criterion == 'entropy' else classifier.dt_gini
        plt.figure(figsize=(20, 10))
        plot_tree(model, feature_names=classifier.feature_names,
                  class_names=classifier.class_names, filled=True, rounded=True, fontsize=10)
        plt.title(f'Decision Tree ({criterion.capitalize()})', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'./visualize/{filename}.png', dpi=150)
        plt.close()
    print(f"\n{"-" * 47}\n visualize SAVE!\n{"-" * 47}")


# entry point ของโปรแกรม
if __name__ == "__main__":
    main()