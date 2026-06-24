# 🤟 Sign Language to Text and Speech Conversion

ระบบปัญญาประดิษฐ์เพื่อแปลงภาษามือ (ตัวอักษรภาษาอังกฤษ A-Z) เป็นตัวอักษร ข้อความ และคำพูดแบบเรียลไทม์ (Real-time Sign Language Recognition) โดยพัฒนาด้วยเทคนิค Deep Learning (Convolutional Neural Networks - CNN) ร่วมกับ Computer Vision (OpenCV & Mediapipe) และระบบสังเคราะห์เสียง (Text-to-Speech)

---

## 🌟 ฟีเจอร์หลัก (Key Features)

*   **Real-time Hand Tracking:** ใช้ `cvzone` และ `Mediapipe` ในการตรวจจับและติดตามมืออย่างแม่นยำสูง แม้ในสภาพแสงที่หลากหลาย
*   **Alphabet Recognition (A-Z):** แปลงท่าทางสัญลักษณ์นิ้วมือแทนตัวอักษรภาษาอังกฤษ A ถึง Z โดยใช้โมเดล CNN ที่ผ่านการฝึกฝน
*   **Interactive Tkinter GUI:** หน้าต่างอินเตอร์เฟซผู้ใช้ที่แสดง:
    *   หน้าจอแสดงผลจากกล้องเว็บแคมแบบเรียลไทม์
    *   ตัวอักษรที่ตรวจจับได้ ณ ปัจจุบัน (Current Character)
    *   ประโยคที่สะกดได้จากการป้อนตัวอักษร (Sentence Construction)
    *   ปุ่มล้างข้อความ (Clear) และปุ่มออกเสียงประโยค (Speak)
*   **Word Autocomplete & Spell Check:** ใช้ระบบ `PyEnchant` ในการสะกดคำและแนะนำคำศัพท์ที่ถูกต้องโดยอิงจากตัวอักษรที่พิมพ์
*   **Text-to-Speech (TTS):** สังเคราะห์เสียงพูดภาษาอังกฤษจากคำหรือประโยคที่แปลงได้ผ่าน `pyttsx3`
*   **End-to-End Tools:** มีสคริปต์สำหรับการเก็บข้อมูลรูปภาพ (Data Collection), การสร้างภาพลายเส้นโครงกระดูกนิ้วมือ (Skeleton Extraction) และการฝึกสอนโมเดล (Model Training) ในตัว

---

## 📂 โครงสร้างโฟลเดอร์ในโปรเจกต์ (Project Structure)

```text
├── AtoZ_3.1/                     # ชุดข้อมูลฝึกสอนแยกตามตัวอักษร A-Z (Dataset)
├── images/                       # ผลการทดสอบโมเดลและรูปภาพประกอบประสิทธิภาพ (Loss/Accuracy)
├── Manual.pdf                    # คู่มือการใช้งานอย่างละเอียด
├── final_pred.py                 # โปรแกรมหลักสำหรับการทำนายแบบมี GUI (Tkinter)
├── prediction_wo_gui.py          # โปรแกรมทำนายแบบแสดงผลผ่าน OpenCV (ไม่มี GUI)
├── Training data.py              # สคริปต์สำหรับฝึกสอนโมเดล CNN ด้วย TensorFlow/Keras
├── data_collection_binary.py     # สคริปต์สำหรับเก็บข้อมูลภาพลายเส้นและโครงสร้างมือ
├── data_collection_final.py      # สคริปต์สำหรับบันทึกและจัดการข้อมูลการฝึกสอน
├── cnn8grps_rad1_model.h5        # โมเดล CNN ที่ได้รับการฝึกสอนแล้ว (Weights & Architecture)
├── model_new.json                # โครงสร้างสถาปัตยกรรมของโมเดลในรูปแบบ JSON
├── white.jpg                     # ภาพพื้นหลังสีขาวสำหรับใช้ประมวลผลลายเส้นมือ
└── Test_Sign_Language_To_Text.mp4 # วิดีโอตัวอย่างการทดสอบระบบ
```

---

## 🛠️ ความต้องการของระบบ (Requirements)

โปรเจกต์นี้ทำงานบนภาษา **Python 3.8 - 3.10** และต้องการไลบรารีดังต่อไปนี้:

*   `tensorflow` (หรือ `keras`)
*   `opencv-python` (OpenCV)
*   `cvzone` (สำหรับโมดูลติดตามมือ)
*   `mediapipe`
*   `numpy`
*   `Pillow` (PIL)
*   `pyttsx3` (สำหรับ Text-to-Speech)
*   `pyenchant` (สำหรับตรวจสอบตัวสะกดภาษาอังกฤษ)
*   `scikit-learn` (สำหรับคำนวณ Metrics)
*   `matplotlib` & `seaborn` (สำหรับพล็อตกราฟสรุปผลการเทรน)

---

## 🚀 ขั้นตอนการติดตั้งและการใช้งาน (Installation & Usage)

### 1. โคลนและเตรียมโฟลเดอร์โปรเจกต์
```bash
git clone https://github.com/RUT1516/Sign-Language-To-Text-and-Speech-Conversion-master.git
cd Sign-Language-To-Text-and-Speech-Conversion-master
```

### 2. การติดตั้งไลบรารี (Libraries Installation)
เปิด Terminal หรือ Command Prompt แล้วติดตั้งไลบรารีที่จำเป็น:
```bash
pip install tensorflow opencv-python cvzone mediapipe numpy Pillow pyttsx3 pyenchant scikit-learn matplotlib seaborn
```

> [!NOTE]
> * **สำหรับ Windows:** แนะนำให้ตรวจสอบว่าติดตั้งเครื่องมือจำลอง C++ หรือโปรแกรม `Enchant` แล้วในกรณีที่ติดตั้ง `pyenchant` ไม่ผ่าน
> * **สำหรับ Linux:** อาจจำเป็นต้องติดตั้งแพ็คเกจเพิ่มเติมของระบบ เช่น `sudo apt-get install python3-tk enchant`

### 3. การรันแอปพลิเคชัน (Running the Application)

#### วิธีรันระบบหลักแบบมีหน้าต่าง GUI (แนะนำ):
ระบบจะเปิดกล้องเว็บแคมและหน้าต่างโปรแกรม Tkinter สำหรับสะกดคำ แนะนำคำสะกด และมีปุ่มกดออกเสียง
```bash
python final_pred.py
```

#### วิธีรันแบบรวดเร็วโดยไม่มี GUI:
ทำงานผ่านเฟรม OpenCV โดยตรง เหมาะสำหรับทดสอบประสิทธิภาพความเร็วในการตรวจจับ
```bash
python prediction_wo_gui.py
```

---

## 🧠 การฝึกสอนโมเดลใหม่ (Model Training & Customization)

หากต้องการเก็บภาพชุดข้อมูลใหม่หรือฝึกฝนโมเดลด้วยตัวเอง:

1.  **การเก็บภาพตัวอย่าง:**
    รันสคริปต์ `data_collection_binary.py` หรือ `data_collection_final.py` เพื่อจัดเก็บภาพนิ้วมือในลักษณะต่าง ๆ ลงในไดเรกทอรีข้อมูล
2.  **การเริ่มฝึกสอน (Training):**
    ปรับแต่งพาธของชุดข้อมูลในสคริปต์ `Training data.py` ให้ถูกต้อง จากนั้นเริ่มรันเพื่อสอนโมเดลใหม่:
    ```bash
    python "Training data.py"
    ```
    หลังการเทรนเสร็จสิ้น จะได้โมเดลไฟล์ `.h5` และภาพกราฟแสดงประสิทธิภาพในโฟลเดอร์ `images/`

---

## 📊 ประสิทธิภาพและการประเมินผล (Performance)
ผลลัพธ์ประสิทธิภาพการจำแนกคำและกราฟแสดงความก้าวหน้าในการเรียนรู้ (Accuracy / Loss) จะถูกเก็บไว้ในโฟลเดอร์ images/ ซึ่งแสดงว่าโครงข่ายประสาทแบบ CNN สามารถเข้าถึงระดับความแม่นยำสูงหลังจากฝึกสอนด้วยเทคนิค Data Augmentation
#   S i g n - L a n g u a g e - T o - T e x t - a n d - S p e e c h - C o n v e r s i o n - m a s t e r  
 