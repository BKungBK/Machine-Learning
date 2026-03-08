# ============================================================
#  Lab 5: Multi-Layer Perceptron (MLP)
#  ทำนายสภาพอากาศว่าฝนจะตกหรือไม่
#  ใช้ข้อมูล: เมฆ, อุณหภูมิ, ความชื้น
# ============================================================

# --- Import Library ที่อนุญาตให้ใช้เท่านั้น ---
import json
import pandas as pd
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ตั้งค่าฟอนต์ให้รองรับภาษาไทยในกราฟ
plt.rcParams['font.family'] = 'Tahoma'


# ============================================================
#  CLASS: WeatherMLP
#  รวมทุกฟังก์ชันสำหรับ train และ predict ไว้ในคลาสเดียว
# ============================================================
class WeatherMLP:

    def __init__(self, config_file=None, hidden_layers=(64, 32), activation='relu',
                 max_iter=1000, learning_rate_init=0.001, random_state=42):
        """
        กำหนด Hyperparameters ของโมเดล

        Parameters:
        -----------
        config_file        : str    - เส้นทางไฟล์คอนฟิก (เช่น 'config.json') หากมีจะใช้ค่าจากไฟล์นี้
        hidden_layers      : tuple  - จำนวน neurons ในแต่ละ hidden layer เช่น (64, 32) = 2 ชั้น
        activation         : str    - activation function ('relu', 'tanh', 'logistic')
        max_iter           : int    - จำนวน epoch สูงสุดที่ยอมให้ train
        learning_rate_init : float  - learning rate เริ่มต้น (ยิ่งน้อยยิ่งเรียนช้าแต่แม่นขึ้น)
        random_state       : int    - seed สำหรับให้ผลลัพธ์เหมือนกันทุกครั้ง
        """
        if config_file is not None:
            # ดึงค่าจาก json, ถ้าไม่มีให้ใช้ค่าเริ่มต้น / แปลง list ของ hidden_layers เป็น tuple
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
            self.hidden_layers = tuple(config.get('hidden_layers', hidden_layers))
            self.activation = config.get('activation', activation)
            self.max_iter = config.get('max_iter', max_iter)
            self.learning_rate_init = config.get('learning_rate_init', learning_rate_init)
            self.random_state = config.get('random_state', random_state)
        else:
            self.hidden_layers = hidden_layers
            self.activation = activation
            self.max_iter = max_iter
            self.learning_rate_init = learning_rate_init
            self.random_state = random_state

        self.model = None                       # เก็บโมเดลหลังจาก train เสร็จ
        self.label_encoder = LabelEncoder()     # ใช้แปลง rain label ภาษาไทย → ตัวเลข

        # Ordinal Encoding: แปลงค่า categorical → ตัวเลขที่มีลำดับความหมาย
        # เช่น เมฆ น้อย=0, ปานกลาง=1, มาก=2 (เรียงตามปริมาณ)
        self.cloud_map    = {'น้อย': 0, 'ปานกลาง': 1, 'มาก': 2}
        self.temp_map     = {'ร้อน': 0, 'อบอุ่น': 1, 'เย็น': 2}
        self.humidity_map = {'น้อย': 0, 'ปานกลาง': 1, 'มาก': 2}


    def _preprocess_features(self, data):
        X = pd.DataFrame()
        X['cloud']       = data['cloud'].map(self.cloud_map)        # เมฆ: น้อย/ปานกลาง/มาก → 0/1/2
        X['temperature'] = data['temperature'].map(self.temp_map)   # อุณหภูมิ: ร้อน/อบอุ่น/เย็น → 0/1/2
        X['humidity']    = data['humidity'].map(self.humidity_map)   # ความชื้น: น้อย/ปานกลาง/มาก → 0/1/2
        return X.values  # คืนค่าเป็น numpy array


    def _preprocess_single(self, features_dict):
        # สร้าง DataFrame 1 แถวจาก dict แล้วส่งเข้า _preprocess_features
        row = {
            'cloud':       [features_dict['cloud']],
            'temperature': [features_dict['temperature']],
            'humidity':    [features_dict['humidity']],
        }
        return self._preprocess_features(pd.DataFrame(row))


    def fit(self, data):
        # --- Step 1: Preprocess ---
        X = self._preprocess_features(data)                         # แปลง features → ตัวเลข
        y = self.label_encoder.fit_transform(data['rain'].values)   # แปลง label ภาษาไทย → 0, 1, 2

        # --- Step 2: แบ่ง Train / Test Set (80:20) ---
        # stratify=y เพื่อให้สัดส่วนแต่ละ class เท่ากันใน train และ test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=self.random_state,
            stratify=y
        )

        # --- Step 3: สร้างและ Train MLPClassifier ---
        self.model = MLPClassifier(
            hidden_layer_sizes=self.hidden_layers,        # จำนวน neurons ในแต่ละ hidden layer
            activation=self.activation,                   # activation function ที่เลือก
            solver='adam',                                # ใช้ Adam optimizer (ดีกว่า SGD ทั่วไป)
            learning_rate_init=self.learning_rate_init,   # learning rate เริ่มต้น
            max_iter=self.max_iter,                       # จำนวน epoch สูงสุด
            random_state=self.random_state,               # seed เพื่อผลลัพธ์ที่ reproduce ได้
            verbose=False                                 # ปิดไม่ให้ print ทุก iteration
        )
        self.model.fit(X_train, y_train)    # เริ่ม train โมเดล (forward + backprop วนซ้ำ)

        # เก็บ test set ไว้ใช้ใน evaluate() และ plot_confusion_matrix()
        self.X_test = X_test
        self.y_test = y_test

        print(f"[Training Complete]")
        print(f"  - Iterations used : {self.model.n_iter_}")
        print(f"  - Final Loss      : {self.model.loss_:.6f}")


    def predict(self, features_dict):
        X = self._preprocess_single(features_dict)  # แปลง input → numpy array

        # predict_proba คืนค่า array ของความน่าจะเป็นทุก class เช่น [0.02, 0.08, 0.90]
        proba = self.model.predict_proba(X)[0]

        # แปลง index ของ class กลับเป็น label ภาษาไทย
        classes = self.label_encoder.inverse_transform(self.model.classes_)

        # จับคู่ class name กับ probability แต่ละตัว
        prob_dict = {cls: round(float(p), 6) for cls, p in zip(classes, proba)}

        # class ที่มี probability สูงสุด คือผลทำนาย
        predicted_label = max(prob_dict, key=prob_dict.get)

        return predicted_label, prob_dict


    def evaluate(self):
        y_pred = self.model.predict(self.X_test)    # ทำนายบน test set
        acc = accuracy_score(self.y_test, y_pred)   # คำนวณ accuracy
        classes = self.label_encoder.inverse_transform(self.model.classes_)

        print("\n" + "=" * 55)
        print("  MODEL EVALUATION")
        print("=" * 55)
        print(f"  Network Architecture : {len(self.hidden_layers)} Hidden Layers, Neurons: {self.hidden_layers}")
        print(f"  Activation Function  : {self.activation}")
        print(f"  Accuracy             : {acc:.6f} ({acc * 100:.2f}%)")
        print(f"  Training Iterations  : {self.model.n_iter_}")
        print(f"  Final Loss           : {self.model.loss_:.6f}")
        print()

        # Classification Report แสดง precision, recall, f1 ของแต่ละ class
        print("Classification Report:")
        print(classification_report(self.y_test, y_pred, target_names=classes))

        return y_pred


    def plot_loss_curve(self):
        plt.figure(figsize=(8, 4))
        plt.plot(self.model.loss_curve_, color='steelblue', linewidth=2)
        plt.title('Training Loss Curve', fontsize=14, fontweight='bold')
        plt.xlabel('Iterations')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        import os
        os.makedirs('./visualize', exist_ok=True)
        plt.savefig('./visualize/loss_curve.png', dpi=150)
        plt.close()
        print("  [Saved] ./visualize/loss_curve.png")


    def plot_confusion_matrix(self, y_pred):
        classes = self.label_encoder.inverse_transform(self.model.classes_)
        cm = confusion_matrix(self.y_test, y_pred)  # สร้าง confusion matrix

        plt.figure(figsize=(7, 5))
        # annot=True แสดงตัวเลขในแต่ละช่อง, fmt='d' = integer format
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=classes, yticklabels=classes)
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        import os
        os.makedirs('./visualize', exist_ok=True)
        plt.savefig('./visualize/confusion_matrix.png', dpi=150)
        plt.close()
        print("  [Saved] ./visualize/confusion_matrix.png")


# ============================================================
#  FUNCTION: load_data
#  อ่านข้อมูลจากไฟล์ CSV
# ============================================================
def load_data(filename):
    df = pd.read_csv(filename)
    return df


# ============================================================
#  FUNCTION: display_prediction
#  แสดงผลทำนายในรูปแบบที่กำหนดตามโจทย์
# ============================================================
def display_prediction(features, prediction, probabilities):
    # กำหนดลำดับการแสดง class ให้ตรงกับโจทย์
    order = ['ฝนไม่ตก', 'ฝนตกเล็กน้อย', 'ฝนตกหนัก']

    # confidence คือ probability ของ class ที่ชนะ (สูงสุด)
    confidence = max(probabilities.values()) * 100

    print("=" * 47)
    print("       MLP Weather Prediction")
    print("=" * 47)
    print()
    print("Input Features:")
    print(f"  - เมฆ: {features['cloud']}")
    print(f"  - อากาศ: {features['temperature']}")
    print(f"  - ความชื้น: {features['humidity']}")
    print()
    print("-" * 47)
    print("Prediction Probabilities")
    print("-" * 47)

    # วนแสดงความน่าจะเป็นทีละ class ตามลำดับที่กำหนด
    for cls in order:
        if cls in probabilities:
            p = probabilities[cls]
            label = f"P({cls})"
            print(f"{label:<25} = {p:.6f}")   # ปัดทศนิยม 6 ตำแหน่งตามโจทย์

    print()
    print(f"MLP Prediction: {prediction}")
    print(f"Confidence: {confidence:.2f}%")
    print("=" * 47)


# ============================================================
#  FUNCTION: compare_hyperparameters
#  ทดลองปรับ Hyperparameters แล้วเปรียบเทียบผลลัพธ์
# ============================================================
def compare_hyperparameters(X_train, X_test, y_train, y_test):
    # รายการ config ที่จะทดลอง
    configs = [
        {'hidden_layer_sizes': (32,),         'activation': 'relu',     'label': '(32,)         relu    '},
        {'hidden_layer_sizes': (64, 32),      'activation': 'relu',     'label': '(64, 32)      relu    '},
        {'hidden_layer_sizes': (128, 64, 32), 'activation': 'relu',     'label': '(128, 64, 32) relu    '},
        {'hidden_layer_sizes': (64, 32),      'activation': 'tanh',     'label': '(64, 32)      tanh    '},
        {'hidden_layer_sizes': (64, 32),      'activation': 'logistic', 'label': '(64, 32)      logistic'},
    ]

    print(f"\n{'Config':<30} {'Train Acc':>10} {'Test Acc':>10} {'Iter':>8}")
    print("-" * 62)

    for cfg in configs:
        # สร้างและ train แต่ละ config
        clf = MLPClassifier(
            hidden_layer_sizes=cfg['hidden_layer_sizes'],
            activation=cfg['activation'],
            solver='adam',
            max_iter=1000,
            random_state=42,
            verbose=False
        )
        clf.fit(X_train, y_train)

        # คำนวณ accuracy ของทั้ง train และ test
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc  = accuracy_score(y_test,  clf.predict(X_test))

        print(f"  {cfg['label']:<28} {train_acc:>10.4f} {test_acc:>10.4f} {clf.n_iter_:>8}")


# ============================================================
#  MAIN: จุดเริ่มต้นโปรแกรม
# ============================================================
def main():

    # ── 1. โหลดข้อมูล ───────────────────────────────────────
    data = load_data('./data/weather_data.csv')
    print(f"โหลดข้อมูลสำเร็จ: {len(data)} รายการ")
    print(f"\nการกระจายของ class:")
    print(data['rain'].value_counts().to_string())

    # ── 2. สร้างและ Train โมเดล ──────────────────────────────
    print("\n" + "=" * 55)
    print("  TRAINING MODEL")
    print("=" * 55)

    # กำหนด hyperparameters โดยอ่านจากไฟล์ config.json
    mlp = WeatherMLP(config_file='./Lab5/config.json')
    mlp.fit(data)  # train โมเดล

    # ── 3. ประเมินประสิทธิภาพ ────────────────────────────────
    y_pred = mlp.evaluate()

    # ── 4. บันทึกกราฟ ────────────────────────────────────────
    print("\nบันทึกกราฟ...")
    mlp.plot_loss_curve()                  # loss curve แสดงการลดลงของ loss ระหว่าง train
    mlp.plot_confusion_matrix(y_pred)      # confusion matrix แสดงการทำนายถูก/ผิด

    # ── 5. ทดสอบ Test Cases ──────────────────────────────────
    # test cases ตามที่โจทย์กำหนด
    test_cases = [
        {'cloud': 'มาก',      'temperature': 'เย็น',   'humidity': 'มาก'},       # TC1
        {'cloud': 'น้อย',     'temperature': 'ร้อน',   'humidity': 'น้อย'},      # TC2
        {'cloud': 'ปานกลาง', 'temperature': 'อบอุ่น', 'humidity': 'ปานกลาง'},   # TC3
        {'cloud': 'มาก',      'temperature': 'ร้อน',   'humidity': 'น้อย'},      # TC4
        {'cloud': 'น้อย',     'temperature': 'เย็น',   'humidity': 'มาก'},       # TC5
    ]

    print("\n" + "=" * 60)
    print("               TEST PREDICTIONS")
    print("=" * 60)

    for i, test in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        prediction, probabilities = mlp.predict(test)        # ทำนาย
        display_prediction(test, prediction, probabilities)   # แสดงผล

    # ── 6. เปรียบเทียบ Hyperparameters ──────────────────────
    print("\n\n" + "=" * 62)
    print("  HYPERPARAMETER COMPARISON")
    print("=" * 62)

    # เตรียม dataset สำหรับ comparison (ทำ encoding ด้วยตัวเอง)
    le = LabelEncoder()
    cloud_map    = {'น้อย': 0, 'ปานกลาง': 1, 'มาก': 2}
    temp_map     = {'ร้อน': 0, 'อบอุ่น': 1, 'เย็น': 2}
    humidity_map = {'น้อย': 0, 'ปานกลาง': 1, 'มาก': 2}

    X_all = np.column_stack([
        data['cloud'].map(cloud_map),
        data['temperature'].map(temp_map),
        data['humidity'].map(humidity_map),
    ])
    y_all = le.fit_transform(data['rain'])

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )

    compare_hyperparameters(X_train, X_test, y_train, y_test)


# ── Entry Point ──────────────────────────────────────────────
if __name__ == "__main__":
    main()