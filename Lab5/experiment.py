# ============================================================
# การทดลองและวิเคราะห์ผล MLP Classifier (Lab 5)
# แบ่งเป็น 3 ส่วน: ทดลอง Hyperparameters, วิเคราะห์ผลลัพธ์, และการพัฒนาเพิ่มเติม
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ============================================================
# 0. โหลดและเตรียมข้อมูล
# ============================================================
def load_and_preprocess_data(filepath='weather_data.csv'):
    df = pd.read_csv(filepath)
    
    # Ordinal Encoding สำหรับ Features
    cloud_map    = {'น้อย': 0, 'ปานกลาง': 1, 'มาก': 2}
    temp_map     = {'ร้อน': 0, 'อบอุ่น': 1, 'เย็น': 2}
    humidity_map = {'น้อย': 0, 'ปานกลาง': 1, 'มาก': 2}
    
    X = pd.DataFrame()
    X['cloud']       = df['cloud'].map(cloud_map)
    X['temperature'] = df['temperature'].map(temp_map)
    X['humidity']    = df['humidity'].map(humidity_map)
    
    # Label Encoding สำหรับ Target
    le = LabelEncoder()
    y = le.fit_transform(df['rain'])
    
    return X.values, y, le.classes_, le

# ============================================================
# ส่วนที่ 1: การทดลองปรับ Hyperparameters
# ============================================================
def part1_experiments(X_train, X_test, y_train, y_test):
    print("=" * 65)
    print("  ส่วนที่ 1: การทดลองปรับ Hyperparameters")
    print("=" * 65)
    
    # 1.1 เปลี่ยนจำนวน Hidden Layers และ Neurons
    print("\n[1.1] ทดลองเปลี่ยนจำนวน Hidden Layers และ Neurons:")
    layers_configs = [(16,), (32,), (64, 32), (128, 64, 32)]
    for layers in layers_configs:
        mlp = MLPClassifier(hidden_layer_sizes=layers, max_iter=1000, random_state=42)
        mlp.fit(X_train, y_train)
        acc = accuracy_score(y_test, mlp.predict(X_test))
        print(f"  - โครงสร้าง {str(layers):<15}: Accuracy (Test) = {acc:.4f}")
        
    # 1.2 เปลี่ยน Activation Function
    print("\n[1.2] ทดลองเปลี่ยน Activation Function (ReLU, tanh, sigmoid/logistic):")
    activations = ['relu', 'tanh', 'logistic']
    for act in activations:
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation=act, max_iter=1000, random_state=42)
        mlp.fit(X_train, y_train)
        acc = accuracy_score(y_test, mlp.predict(X_test))
        print(f"  - Activation {act:<10}: Accuracy (Test) = {acc:.4f}")

    # 1.3 เปลี่ยน Learning Rate และสังเกต Loss Curve
    print("\n[1.3] ทดลองเปลี่ยน Learning Rate และสังเกต Loss Curve (บันทึกกราฟ):")
    learning_rates = [0.1, 0.01, 0.001]
    plt.figure(figsize=(9, 5))
    
    for lr in learning_rates:
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), learning_rate_init=lr, max_iter=1000, random_state=42)
        mlp.fit(X_train, y_train)
        plt.plot(mlp.loss_curve_, label=f"LR = {lr}")
        acc = accuracy_score(y_test, mlp.predict(X_test))
        print(f"  - LR = {lr:<7}: Test Acc = {acc:.4f}, Iterations = {mlp.n_iter_:<3}, Final Loss = {mlp.loss_:.6f}")
        
    plt.title("Loss Curves with Different Learning Rates", fontsize=14, fontweight='bold')
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('experiment_loss_curves.png', dpi=150)
    plt.close()
    print("  >> บันทึกกราฟเปรียบเทียบ Loss Curve ไว้ที่ 'experiment_loss_curves.png'")

# ============================================================
# ส่วนที่ 2: การวิเคราะห์ผลลัพธ์
# ============================================================
def part2_analysis(X_train, X_test, y_train, y_test, target_names):
    print("\n" + "=" * 65)
    print("  ส่วนที่ 2: การวิเคราะห์ผลลัพธ์")
    print("=" * 65)
    
    # Train โมเดลด้วยค่าที่ลงตัว
    best_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=1000, random_state=42)
    best_mlp.fit(X_train, y_train)
    y_pred = best_mlp.predict(X_test)
    
    # 2.1 Confusion Matrix และวิเคราะห์การทำนายผิดพลาด
    print("\n[2.1] สร้าง Confusion Matrix และวิเคราะห์กรณีที่ทำนายผิดพลาด:")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', xticklabels=target_names, yticklabels=target_names)
    plt.title("Confusion Matrix (MLP)", fontsize=14, fontweight='bold')
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig('experiment_confusion_matrix.png', dpi=150)
    plt.close()
    print("  >> บันทึกกราฟ Confusion Matrix ไว้ที่ 'experiment_confusion_matrix.png'\n")
    
    # วิเคราะห์ข้อมูลที่ทำนายผิด
    cloud_rev = {0: 'น้อย', 1: 'ปานกลาง', 2: 'มาก'}
    temp_rev  = {0: 'ร้อน', 1: 'อบอุ่น', 2: 'เย็น'}
    hum_rev   = {0: 'น้อย', 1: 'ปานกลาง', 2: 'มาก'}
    
    misclassified = np.where(y_test != y_pred)[0]
    print(f"  - พบการทำนายผิดพลาด {len(misclassified)} จากทั้งหมด {len(y_test)} รายการใน Test Set ได้แก่:")
    for idx in misclassified:
        true_label = target_names[y_test[idx]]
        pred_label = target_names[y_pred[idx]]
        f_cloud = cloud_rev[X_test[idx][0]]
        f_temp  = temp_rev[X_test[idx][1]]
        f_hum   = hum_rev[X_test[idx][2]]
        print(f"    * ทำนาย: '{pred_label}' (ที่จริงคือ: '{true_label}') | ฟีเจอร์: [เมฆ:{f_cloud}, อากาศ:{f_temp}, ความชื้น:{f_hum}]")

    # 2.2 Precision, Recall, F1-Score
    print("\n[2.2] คำนวณ Precision, Recall, F1-Score สำหรับตัว MLP Classifier:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # 2.3 เปรียบเทียบกับ Naive Bayes (วิถีความน่าจะเป็นจาก Lab 2)
    print("\n[2.3] เปรียบเทียบผลลัพธ์กับ Naive Bayes Classification (Lab 2):")
    # ใช้ CategoricalNB (เหมาะกับข้อมูล Categorical ที่เราทำ Ordinal Encoding ไว้) พร้อม Alpha=1
    nb = CategoricalNB(alpha=1.0)
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)
    
    print("  Classification Report (Naive Bayes):")
    print(classification_report(y_test, y_pred_nb, target_names=target_names))
    
    mlp_acc = accuracy_score(y_test, y_pred)
    nb_acc = accuracy_score(y_test, y_pred_nb)
    print(f"  สรุป Accuracy -> MLP: {mlp_acc:.4f} | Naive Bayes: {nb_acc:.4f}")

# ============================================================
# ส่วนที่ 3: การพัฒนาเพิ่มเติม
# ============================================================
def part3_advanced(X, y):
    print("\n" + "=" * 65)
    print("  ส่วนที่ 3: การพัฒนาเพิ่มเติม")
    print("=" * 65)
    
    # 3.1 5-Fold Cross Validation
    print("\n[3.1] ใช้ Cross-Validation เพื่อประเมินประสิทธิภาพที่แม่นยำยิ่งขึ้น (5-Fold):")
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
    cv_scores = cross_val_score(mlp, X, y, cv=5)
    print(f"  - ความแม่นยำรายรอบ (Folds): {cv_scores}")
    print(f"  - ความแม่นยำเฉลี่ย: {cv_scores.mean():.4f} (+/- สันนิษฐานความผันผวนของรอบ {cv_scores.std():.4f})")
    
    # 3.2 & 3.3 Grid Search & Regularization (L2 / Alpha เพื่อป้องกัน Overfitting)
    print("\n[3.2 & 3.3] ใช้ Grid Search หา Hyperparameters ที่ดีที่สุด พร้อมปรับ Regularization (Alpha):")
    # L2 Regularization (Alpha) ใน MLP ทำหน้าที่คล้าย Weight Decay ป้องกัน Overfitting เสมือน Dropout ของโครงข่ายลึก
    param_grid = {
        'hidden_layer_sizes': [(32,), (64, 32), (128, 64)],
        'activation': ['relu', 'tanh'],
        'alpha': [0.0001, 0.001, 0.01, 0.1] # ปรับค่า L2 Regularization Penalty
    }
    
    print("  ... กำลังจูนโมเดล (ใช้เวลาสักครู่) ...")
    grid = GridSearchCV(MLPClassifier(max_iter=1000, random_state=42), param_grid, cv=3, n_jobs=-1, verbose=0)
    grid.fit(X, y)
    
    print(f"  - ✅ Best Parameters ที่พบ : {grid.best_params_}")
    print(f"  - ✅ Best CV Accuracy       : {grid.best_score_:.4f}")

# ============================================================
# Entry Point
# ============================================================
def main():
    try:
        # 1. โหลดข้อมูล
        X, y, target_names, le = load_and_preprocess_data('weather_data.csv')
        
        # 2. แบ่งข้อมูล Train 80% / Test 20% แบบรักษาสัดส่วน (Stratify)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 3. รันการทดลองทั้ง 3 ส่วน
        part1_experiments(X_train, X_test, y_train, y_test)
        part2_analysis(X_train, X_test, y_train, y_test, target_names)
        part3_advanced(X, y)
        
    except Exception as e:
        print(f"เกิดข้อผิดพลาดในการรันโปรแกรม: {e}")

if __name__ == "__main__":
    main()
