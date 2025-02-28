import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # แก้ไขการ import
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ตั้งค่า GPU (ไม่บังคับ แต่แนะนำ)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # ใช้ GPU 0 (เปลี่ยนหากคุณมี GPU หลายตัว)
print(tf.__version__)
print(tf.config.list_physical_devices('GPU'))  # ตรวจสอบว่าตรวจพบ GPU หรือไม่

# --- การเพิ่มข้อมูล (Data Augmentation) และตัวสร้าง (Generators) ---

train_datagen = ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2  # เพิ่มการแบ่งข้อมูลสำหรับตรวจสอบ (validation) ที่นี่
)

test_datagen = ImageDataGenerator(rescale=1./255)

training_set = train_datagen.flow_from_directory(
    r'C:\Users\bangd\OneDrive\Desktop\Sign-Language-To-Text-Conversion-main\dataSet\trainingData',  # Path ข้อมูลการฝึกของคุณ
    target_size=(128, 128),
    batch_size=10,
    color_mode='grayscale',
    class_mode='categorical',
    subset='training'  # ระบุชุดย่อยสำหรับการฝึก
)

# สร้างชุดข้อมูลตรวจสอบ (validation set) โดยใช้ ImageDataGenerator เดียวกัน
validation_set = train_datagen.flow_from_directory(
    r'C:\Users\bangd\OneDrive\Desktop\Sign-Language-To-Text-Conversion-main\dataSet\trainingData',  # Path ข้อมูลการฝึกของคุณ
    target_size=(128, 128),
    batch_size=10,
    color_mode='grayscale',
    class_mode='categorical',
    subset='validation'  # ระบุชุดย่อยสำหรับการตรวจสอบ
)


test_set = test_datagen.flow_from_directory(
    r'C:\Users\bangd\OneDrive\Desktop\Sign-Language-To-Text-Conversion-main\dataSet\testingData', # Path ข้อมูลการทดสอบของคุณ
    target_size=(128, 128),
    batch_size=10,
    color_mode='grayscale',
    class_mode='categorical',
    shuffle=False  # สำคัญมาก: ปิดการสับเปลี่ยนลำดับข้อมูลสำหรับการประเมิน
)

# --- การกำหนด Model ---

classifier = Sequential()  # ใช้ Sequential API

classifier.add(Conv2D(filters=32, kernel_size=3, padding="same", activation="relu", input_shape=(128, 128, 1))) # เพิ่ม input_shape
classifier.add(MaxPooling2D(pool_size=2, strides=2, padding='valid'))
classifier.add(Conv2D(filters=32, kernel_size=3, padding="same", activation="relu")) # เพิ่มชั้น Conv2D
classifier.add(MaxPooling2D(pool_size=2, strides=2, padding='valid')) # เพิ่มชั้น Maxpooling2D
classifier.add(Flatten())
classifier.add(Dense(units=128, activation='relu'))
classifier.add(Dropout(0.40))
classifier.add(Dense(units=96, activation='relu'))
classifier.add(Dropout(0.40))
classifier.add(Dense(units=64, activation='relu'))
classifier.add(Dense(units=27, activation='softmax'))

classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
classifier.summary()



# --- ฟังก์ชันสำหรับการพล็อต (เหมือนเดิม) ---

def plot_training_history(history):
    epochs = range(1, len(history.history['loss']) + 1)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    # กราฟ Accuracy
    axs[0].plot(epochs, history.history['accuracy'], label="Training accuracy", color='blue')
    axs[0].plot(epochs, history.history['val_accuracy'], label="Validation accuracy", color='orange')
    axs[0].set_xlabel("Epoch")
    axs[0].set_ylabel("Accuracy")
    axs[0].legend()
    axs[0].set_title("(a) Accuracy")

    # กราฟ Loss
    axs[1].plot(epochs, history.history['loss'], label="Training loss", color='blue')
    axs[1].plot(epochs, history.history['val_loss'], label="Validation loss", color='orange')
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Loss")
    axs[1].legend()
    axs[1].set_title("(b) Loss")

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred, labels, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(12, 10))  # ปรับขนาดรูปให้ใหญ่ขึ้น
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)  # เปลี่ยน cmap
    plt.xlabel("Predicted labels")
    plt.ylabel("True labels")
    plt.title(title)
    plt.show()



# --- การ Training ด้วย EarlyStopping ---
early_stopping = EarlyStopping(
    monitor='val_loss',  # ตรวจสอบค่า validation loss
    patience=10,          # หยุดหลังจาก 10 epochs ที่ไม่มีการปรับปรุง
    restore_best_weights=True, # คืนค่า weights ที่ดีที่สุด
    verbose=1
)

history = classifier.fit(
    training_set,
    epochs=5,  # กำหนดจำนวน epochs ที่สูงขึ้น (EarlyStopping จะหยุดเอง)
    validation_data=validation_set,
    callbacks=[early_stopping]  # เพิ่ม callback
)


# --- การประเมิน ---

plot_training_history(history)

y_true = test_set.classes
y_pred = classifier.predict(test_set)
y_pred_classes = np.argmax(y_pred, axis=1)

labels = list(test_set.class_indices.keys())
plot_confusion_matrix(y_true, y_pred_classes, labels, title="(c) Confusion Matrix")


# --- การบันทึก Model ---

model_json = classifier.to_json()
with open("model_new.json", "w") as json_file:
    json_file.write(model_json)
print('Model Saved')
classifier.save_weights('model_new.h5')
print('Weights saved')