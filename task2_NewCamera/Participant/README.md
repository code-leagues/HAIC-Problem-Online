# กล้องตัวใหม่ (New Camera)

> **ไฟล์ใน repo นี้ไม่มีภาพข้อมูลและไฟล์ weight** (ใหญ่เกินสำหรับ git)
> ภาพ data/train/, data/target_unlabeled/, data/val/ และ models/resnet18.pth อยู่ใน student.zip ที่กรรมการแจก
> (หรือโหลด weight เองตาม models/README.md) — แตกไฟล์ให้โครงสร้างโฟลเดอร์ตรงกับที่ระบุในข้อ 3

## 1. เรื่องราว

ทีมหุ่นยนต์ของโรงเรียนสอนให้หุ่นยนต์จำ "ป้ายสัญลักษณ์" 10 แบบ จากภาพที่ถ่ายด้วยกล้องคุณภาพดีในห้องแล็บ
แต่วันแข่งจริง หุ่นยนต์ต้องใช้กล้องอีกตัวหนึ่งในสภาพแวดล้อมที่ต่างออกไป ภาพที่ได้จึงหน้าตาไม่เหมือนภาพที่ใช้ฝึก
ทีมไม่มีเวลาติด label ให้ภาพจากกล้องตัวใหม่ แต่ถ่ายภาพจากกล้องตัวนั้นเก็บไว้ได้จำนวนหนึ่ง

งานของคุณคือสร้างตัวจำแนกภาพที่ทำงานได้ดีกับ **ภาพจากกล้องตัวใหม่**

## 2. งาน

- **Input:** ภาพสี RGB ขนาด 224 x 224 (ไฟล์ `.jpg`) หนึ่งภาพมีสัญลักษณ์หนึ่งชิ้น
- **Output:** หมายเลข class (จำนวนเต็ม 0-9) ของสัญลักษณ์ในภาพ

| label | class | label | class |
|---|---|---|---|
| 0 | star (ดาว) | 5 | ring (วงแหวน) |
| 1 | heart (หัวใจ) | 6 | lightning (สายฟ้า) |
| 2 | arrow (ลูกศร) | 7 | house (บ้าน) |
| 3 | crescent (พระจันทร์เสี้ยว) | 8 | fish (ปลา) |
| 4 | cross (กากบาท/บวก) | 9 | cloud (เมฆ) |

สัญลักษณ์แต่ละชิ้นมีสัดส่วน ขนาด ตำแหน่ง มุมหมุน สี ลวดลาย และพื้นหลังต่างกัน และอาจถูกวัตถุอื่นบังบางส่วน
**สีและพื้นหลังไม่ได้บอก class**

## 3. ข้อมูล

| โฟลเดอร์ | จำนวนภาพ | กล้อง | label |
|---|---|---|---|
| `data/train/` | 10,000 | กล้องในแล็บ | มี (`data/train_labels.csv`) |
| `data/target_unlabeled/` | 10,000 | กล้องตัวใหม่ | ไม่มี |
| `data/val/` | 5,000 | กล้องตัวใหม่ | ไม่มี (ใช้คิดคะแนน Leaderboard A) |
| test (ซ่อน) | 10,000 | กล้องตัวใหม่ | ไม่มี (ใช้คิดคะแนน Leaderboard B) |

- ทุก split มีภาพแต่ละ class จำนวนเท่ากัน
- `target_unlabeled`, `val` และ test มาจากกล้องตัวใหม่ชุดเดียวกัน (การกระจายเดียวกัน) แต่เป็นภาพคนละชุดกัน
- `train_labels.csv` มีคอลัมน์ `filename,label`
- ชื่อไฟล์เป็นสตริงสุ่ม ไม่มีความหมาย

ภาพตัวอย่าง: `statement_examples.png` (แถวบน: train พร้อม label / แถวล่าง: ภาพจากกล้องตัวใหม่ ไม่บอก label)

![examples](statement_examples.png)

## 4. กติกาโมเดล

1. ต้องใช้ backbone **ResNet-18** ที่ให้มาใน `models/resnet18.pth` (torchvision `resnet18`, ImageNet weights) เท่านั้น
   - โหลดด้วย `torchvision.models.resnet18(weights=None)` แล้ว `load_state_dict(torch.load(MODEL_PATH))`
2. **ห้ามเปลี่ยน parameter ของ backbone** (weight และ bias ทุกตัว ต้องเท่ากับไฟล์ที่ให้มาตลอดการรัน)
3. สร้าง **head** ต่อจาก feature ของ backbone ได้อย่างอิสระ แต่ parameter ที่ train ได้ของ head รวมกัน **ไม่เกิน 1,000,000**
4. การประมวลผลอื่นที่ **ไม่ใช้ label** ทำได้ทั้งหมด รวมถึง
   - การเปลี่ยน buffer ของโมเดล (ค่าที่ไม่ใช่ parameter)
   - การใช้ภาพใน `data/target_unlabeled/`, `data/val/` และภาพใน `EVAL_DIR` ระหว่างรัน
5. **ห้าม** ใช้ pretrained model อื่น, ข้อมูลภายนอก, อินเทอร์เน็ต และการ label ภาพด้วยมือ (รวมถึงการดูภาพ val/test แล้วเขียนคำตอบเอง)

## 5. ข้อจำกัด

| รายการ | ค่า |
|---|---|
| เวลาสอบ | 3 ชั่วโมง |
| เวลารัน notebook ตอนตรวจ (ทั้ง train head และ predict ภาพ test 10,000 ภาพ) | ไม่เกิน **10 นาที** |
| เครื่องตรวจ | GPU NVIDIA T4 16 GB, ไม่มีอินเทอร์เน็ต |
| จำนวนครั้งที่ส่ง CSV ของ val (Leaderboard A) | ไม่เกิน **30 ครั้ง** |
| ไลบรารี | ตาม `requirements.txt` ของเครื่องตรวจ (Python 3.11, torch 2.5.1, torchvision 0.20.1, numpy, pillow, scikit-learn, pandas) |

notebook ที่รันเกินเวลา, error, ต่ออินเทอร์เน็ต หรือเขียนไฟล์ผิดรูปแบบ จะได้ 0 คะแนนในข้อนี้

## 6. การคิดคะแนน

ให้ `raw` = **macro F1** (ค่าเฉลี่ยของ F1 ทั้ง 10 class) ระหว่างคำตอบของคุณกับเฉลย

```
score = clip( 100 * (raw - baseline) / (max - baseline), 0, 100 )
```

- `baseline` = raw ของ `baseline.ipynb` ที่แจกให้
- `max` = 0.9 x raw ของคำตอบของกรรมการ
- ค่า `baseline` และ `max` ของ val และของ test คำนวณแยกกัน และกำหนดไว้ก่อนวันสอบ

| | baseline (raw) | max (raw) |
|---|---|---|
| Leaderboard A (val) | 0.6099 | 0.7666 |
| Leaderboard B (test) | กำหนดไว้แล้ว ไม่เปิดเผย | กำหนดไว้แล้ว ไม่เปิดเผย |

**ตัวอย่าง:** ถ้า baseline = 0.60, max = 0.72 และ raw ของคุณ = 0.66
→ score = 100 x (0.66 - 0.60) / (0.72 - 0.60) = **50.0**
(ถ้า raw ≤ 0.60 ได้ 0, ถ้า raw ≥ 0.72 ได้ 100)

**คะแนนอย่างเป็นทางการ** มาจาก Leaderboard B เท่านั้น คือกรรมการนำ notebook สุดท้ายของคุณไปรันกับภาพ test ที่ซ่อนไว้

## 7. วิธีส่งงาน

### 7.1 ระหว่างสอบ (Leaderboard A)
ส่งไฟล์ CSV ที่ทำนายภาพ **ทุกภาพ** ใน `data/val/` (5,000 แถว)

### 7.2 จบสอบ (Leaderboard B)
ส่ง `solution.ipynb` **ไฟล์เดียว** ซึ่งต้อง
1. รันจากเซลล์แรกถึงเซลล์สุดท้ายได้เองแบบ offline (กรรมการจะรันด้วย kernel ใหม่)
2. อ่าน path จาก environment variable ต่อไปนี้ (ห้าม hard-code path)

| ตัวแปร | ความหมาย |
|---|---|
| `DATA_DIR` | โฟลเดอร์ที่มี `train/`, `train_labels.csv`, `target_unlabeled/`, `val/` (โครงสร้างเหมือน `data/`) |
| `MODEL_PATH` | path ของ `resnet18.pth` |
| `EVAL_DIR` | โฟลเดอร์ภาพที่ต้องทำนาย (ตอนตรวจ = ภาพ test 10,000 ภาพ) |
| `OUTPUT_PATH` | path ของไฟล์ CSV ที่ต้องเขียน |

3. เขียน CSV ที่ `OUTPUT_PATH` ให้ครบ **ทุกภาพ** ใน `EVAL_DIR` ภาพละหนึ่งแถว

### 7.3 รูปแบบ CSV

```
filename,label
0a1b2c3d4e5f6a7b.jpg,3
f0e1d2c3b4a59687.jpg,7
...
```

- header ต้องเป็น `filename,label` พอดี
- `filename` = ชื่อไฟล์ (ไม่มีโฟลเดอร์), `label` = จำนวนเต็ม 0-9
- ห้ามมีแถวซ้ำ ห้ามขาด ห้ามมีชื่อไฟล์ที่ไม่อยู่ใน `EVAL_DIR` ห้ามมีช่องว่าง ลำดับแถวไม่สำคัญ
- ดู `sample_submission.csv` เป็นตัวอย่าง

`baseline.ipynb` แสดงวิธีอ่าน environment variable, โหลด backbone และเขียนไฟล์ส่งงานที่ถูกรูปแบบ
ถ้าไม่ได้ตั้ง environment variable ไว้ baseline จะใช้ค่า default สำหรับรันในโฟลเดอร์นี้
(`DATA_DIR=data`, `MODEL_PATH=models/resnet18.pth`, `EVAL_DIR=data/val`, `OUTPUT_PATH=submission.csv`)
