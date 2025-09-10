import os, cv2, numpy as np, pickle
from pathlib import Path

dataset_dir = "dataset"
model_dir = "models"
Path(model_dir).mkdir(exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

current_id = 0
label_ids = {}
x_train = []
y_labels = []

for root, dirs, files in os.walk(dataset_dir):
    for file in files:
        if file.lower().endswith(("png","jpg","jpeg")):
            path = os.path.join(root, file)
            label = os.path.basename(root)
            if label not in label_ids:
                label_ids[label] = current_id
                current_id += 1
            id_ = label_ids[label]
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            faces = face_cascade.detectMultiScale(image, 1.1, 5)
            for (x,y,w,h) in faces:
                roi = image[y:y+h, x:x+w]
                roi = cv2.resize(roi, (200,200))
                x_train.append(roi)
                y_labels.append(id_)

recognizer.train(x_train, np.array(y_labels))
recognizer.write(os.path.join(model_dir, "trainer.yml"))

with open(os.path.join(model_dir, "labels.pickle"), "wb") as f:
    pickle.dump(label_ids, f)

print("✅ Training completed.")
