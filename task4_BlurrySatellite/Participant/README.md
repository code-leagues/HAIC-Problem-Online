# ดาวเทียมตาพร่า (Blurry-Eyed Satellite)

> **หมายเหตุ:** ไฟล์ข้อมูล `data/dev/` และ `data/val/` (ไฟล์ `.npy` รวม ~106 MB) แจกแยกใน `student.zip`
> ใน repo นี้มีเฉพาะ `data/wavelengths.csv`

## 1. เรื่องราว

ดาวเทียมสำรวจดวงเล็กของทีมคุณติดกล้อง **hyperspectral** ซึ่งวัดแสงสะท้อนจากพื้นโลกได้ 160 ช่วงความยาวคลื่น (band) ตั้งแต่ 400 ถึง 2500 nm
แต่ละ pixel จึงเป็น "สเปกตรัม" ยาว 160 ค่า ไม่ใช่แค่สี RGB 3 ค่า นักวิทยาศาสตร์ใช้สเปกตรัมนี้บอกว่าพื้นตรงนั้นเป็นพืช ดิน น้ำ แร่ หรือสิ่งปลูกสร้าง

ปัญหาคือกล้องตัวนี้ราคาถูก ภาพที่ส่งลงมาจึงเต็มไปด้วยความเสียหายจากเซนเซอร์หลายแบบ และบางค่าก็หายไประหว่างส่งข้อมูล
งานของคุณคือ **กู้ภาพที่สะอาดกลับคืนมา** ให้ใกล้ความจริงที่สุด

## 2. งาน

- **Input:** scene ละ 1 ไฟล์ `<scene_id>.npy` เป็น array `float16` ขนาด `(96, 96, 160)` = (แถว, คอลัมน์, band)
  - ค่า `NaN` หมายถึงไม่มีข้อมูลตรงนั้น
- **Output:** ภาพสะอาดที่ประมาณได้ ขนาด `(96, 96, 160)` ต่อ scene **ทุกตำแหน่ง** รวมทั้งตำแหน่งที่เป็น `NaN` ใน input
- แต่ละ scene เป็นพื้นที่คนละแห่ง มีวัสดุและสภาพความเสียหายต่างกัน

## 3. ข้อมูล

```
data/
├── wavelengths.csv          # band -> ความยาวคลื่น (nm)
├── dev/
│   ├── noisy/<id>.npy       # 8 scenes: ภาพที่เสียหาย
│   └── clean/<id>.npy       # 8 scenes: ภาพสะอาดของ scene เดียวกัน (ไว้ทดลองและวัดผลเอง)
└── val/<id>.npy             # 20 scenes: ภาพที่เสียหาย ไม่มีภาพสะอาด (ส่งดู Leaderboard A)
```

| ชุด | จำนวน scene | ได้รับ |
|---|---|---|
| dev | 8 | ภาพเสียหาย + ภาพสะอาด |
| val | 20 | ภาพเสียหาย |
| test | 40 | ไม่ได้รับ (กรรมการใช้ตัดสินจริง) |

- dev, val และ test สร้างด้วยกระบวนการเดียวกัน แต่เป็นคนละพื้นที่
- ภาพสะอาดคือค่าที่เซนเซอร์ "ควรวัดได้" ถ้าไม่มีความเสียหายใด ๆ
- `statement_examples.png` แสดงตัวอย่าง scene จาก dev (สีขาว = NaN)

![examples](statement_examples.png)

## 4. กติกา

- ใช้วิธีใดก็ได้ (เช่น linear algebra, PCA, regression, filtering, neural network) ที่รันจบภายในเวลาที่กำหนด
- ใช้ข้อมูลใน `data/` ได้ทั้งหมด รวมถึงภาพสะอาดของ dev และภาพเสียหายของ scene ที่กำลังประมวลผล
- **ห้าม** ใช้ pretrained model ข้อมูลภายนอก อินเทอร์เน็ต หรือแก้ค่าด้วยมือ

## 5. ข้อจำกัด

- notebook ต้องรันจบภายใน **10 นาที** ซึ่งรวมการอ่านข้อมูลและการประมวลผลทุก scene ใน `EVAL_DIR` (test มี 40 scene)
- เครื่องตรวจ: CPU 4 core, RAM 16 GB, GPU T4 16 GB (ไม่จำเป็นต้องใช้) ไม่มีอินเทอร์เน็ต
- ไลบรารีที่มี: `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `torch` (เวอร์ชันดู `requirements.txt`)
- ส่ง Leaderboard A ได้ไม่เกิน **30 ครั้ง** ตลอดการแข่ง

## 6. การคิดคะแนน

ต่อ scene ให้ `X` เป็นภาพสะอาด และ `X̂` เป็นภาพที่คุณส่ง

```
SER_dB = 10 · log10( Σ (X − mean_band(X))²  /  Σ (X̂ − X)² )
```

- `mean_band(X)` คือค่าเฉลี่ยของแต่ละ band ทั้งภาพ ผลรวมคิดทุก pixel และทุก band
- ถ้าส่ง `X̂` = ค่าเฉลี่ยของแต่ละ band จะได้ 0 dB ทุก ๆ 10 dB ที่เพิ่มขึ้นหมายถึง error เล็กลง 10 เท่า
- SER ของแต่ละ scene ถูกจำกัดไว้ในช่วง [−20, 100] แล้วเฉลี่ยทุก scene ได้เป็น `raw`

```
score = clip( 100 · (raw − baseline) / (max − baseline), 0, 100 )
```

- `baseline` = raw ของ `baseline.ipynb` (val ≈ **4.7 dB**)
- `max` = raw ของคำตอบอ้างอิงของกรรมการ ซึ่งกำหนดไว้ก่อนวันแข่งและไม่เปิดเผย
- คิดแยกสำหรับ val และ test

**ตัวอย่าง:** ถ้า baseline = 4.7 dB, max = 20.7 dB และ notebook ของคุณได้ raw = 12.7 dB
→ score = 100 · (12.7 − 4.7) / (20.7 − 4.7) = **50**

## 7. วิธีส่งงาน

**ระหว่างแข่ง (Leaderboard A):** อัปโหลดไฟล์ `.npz` ของ val (20 scene)

**จบการแข่ง (Leaderboard B):** ส่ง `solution.ipynb` หนึ่งไฟล์ กรรมการจะรันจากต้นจนจบแบบ offline กับ test โดยตั้ง environment variable ดังนี้

| ตัวแปร | ความหมาย |
|---|---|
| `DATA_DIR` | โฟลเดอร์ `data/` ด้านบน |
| `EVAL_DIR` | โฟลเดอร์ที่มี `<scene_id>.npy` ที่ต้องกู้ภาพ |
| `OUTPUT_PATH` | path ของไฟล์ `.npz` ที่ต้องเขียน |

ไฟล์ส่งต้องเป็น `.npz` ที่มี key = `scene_id` (ชื่อไฟล์ไม่รวม `.npy`) ครบทุก scene ใน `EVAL_DIR` ไม่มี key เกิน
ค่าแต่ละ key เป็น array ตัวเลขจริงขนาด `(96, 96, 160)` ที่ไม่มี `NaN` หรือ `inf` (แนะนำ `float16` เพื่อให้ไฟล์เล็ก)

```python
import glob, os
import numpy as np

EVAL_DIR = os.environ["EVAL_DIR"]
OUTPUT_PATH = os.environ["OUTPUT_PATH"]

out = {}
for f in sorted(glob.glob(os.path.join(EVAL_DIR, "*.npy"))):
    scene_id = os.path.splitext(os.path.basename(f))[0]
    Y = np.load(f)                       # (96, 96, 160) float16, NaN = missing
    X_hat = my_denoise(Y)                # <- วิธีของคุณ
    out[scene_id] = X_hat.astype(np.float16)
np.savez_compressed(OUTPUT_PATH, **out)
```

ดูตัวอย่างที่รันได้ครบใน `baseline.ipynb` ซึ่งวัด SER บน dev ให้ด้วย
