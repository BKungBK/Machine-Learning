# ============================================================
# Lab 1: การนำเข้าและประมวลผลข้อมูล CSV สำหรับ Machine Learning
# ชื่อ: นายอัสนีย์ วงศ์สุวรรณ
# รหัส: 16740491002
# ============================================================

import pandas as pd
from sklearn.preprocessing import StandardScaler

# ==========================================
# โหลดข้อมูล
# ==========================================
df = pd.read_csv("data/customer_data.csv")

# ==========================================
# ข้อมูลก่อนทำความสะอาด
# ==========================================

print(f" ข้อมูลก่อนทำความสะอาด \n- จำนวนแถว : {len(df)}\n- ค่าที่หายไปทั้งหมด : {df.isnull().sum()}\n- แถวซ้ำ : {df.duplicated(subset=["Age", "Gender", "Education", "City", "Income", "Purchased"]).sum()}")

# ==========================================
# ทำความสะอาดข้อมูล (Data Cleaning)
# ==========================================

# ลบช่องว่างหัวท้าย strip() + แปลงเป็นตัวเล็ก lower() + เติมค่าว่างด้วย "unknown" fillna("unknown")
for fix in ["Gender", "Education", "City"]:
    df[fix] = df[fix].str.strip().str.lower().fillna("unknown")

# Age: เติมค่าว่างด้วยค่าเฉลี่ย mean() เพราะเป็นตัวเลข
df["Age"] = df["Age"].fillna(df["Age"].mean())

# ลบแถวที่ซ้ำกัน ไม่เอา CustomerID เพราะเป็นลำดับไม่ได้ซ้ำอยู่แล้ว
df = df.drop_duplicates(subset=["Age", "Gender", "Education", "City", "Income", "Purchased"])

# ==========================================
# Encoding (แปลงข้อความเป็นตัวเลข)
# ==========================================

# City → One-Hot Encoding เพราะไม่มีลำดับ ตัวอย่าง Bangkok ไม่ได้ > Phuket
df = pd.get_dummies(df, columns=["City"])

# Education → Label Encoding เพราะมีลำดับ High School < Bachelor < Master < PhD
education_order = {"high school": 0, "bachelor": 1, "master": 2, "phd": 3}
df["Education_Encoded"] = df["Education"].map(education_order)

# Gender → Label Encoding female=0, male=1 เพราะแค่ 0 1
df["Gender_Encoded"] = df["Gender"].map({"female": 0, "male": 1, "unknown": -1})

# Purchased → Label Encoding No=0, Yes=1 เพราะแค่ 0 1
df["Purchased_Encoded"] = df["Purchased"].map({"No": 0, "Yes": 1})

# ลบคอลัมน์ข้อความที่ Encode แล้ว เพื่อความสะอาด
df = df.drop(columns=["Gender", "Education", "Purchased"])

# ==========================================
# Normalization
# ==========================================

# StandardScaler: ทำให้ค่าเฉลี่ย=0, ส่วนเบี่ยงเบนมาตรฐาน=1
# ใช้กับ Age และ Income เพราะค่าต่างกันมาก
scaler = StandardScaler()
df[["Age", "Income"]] = scaler.fit_transform(df[["Age", "Income"]])

# ==========================================
# ข้อมูลหลังทำความสะอาด:
# ==========================================
print(f" ข้อมูลหลังทำความสะอาด \n- จำนวนแถว : {len(df)}\n- ค่าที่หายไปทั้งหมด : {df.isnull().sum()}\n- แถวซ้ำ : {df.duplicated(subset=["Age", "Gender_Encoded", "Education_Encoded", "Income", "Purchased_Encoded"]).sum()}")
print(df)

df.to_csv("data/customer_data_cleaned.csv", index=False)