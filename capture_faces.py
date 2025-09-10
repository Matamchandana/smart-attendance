import os, cv2
from datetime import datetime

# Folder where we save images
base_dir = "dataset"
os.makedirs(base_dir, exist_ok=True)

# Ask for student name
name = input("Enter student name (use_no_spaces): ").strip()
person_dir = os.path.join(base_dir, name)
os.makedirs(person_dir, exist_ok=True)

# Open webcam
cam = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
print("Press SPACE to capture a photo, or Q to quit.")

while True:
    ret, frame = cam.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

    cv2.imshow("Capture Faces", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # Quit
        break
    elif key == 32:  # SPACE pressed
        if len(faces) > 0:
            x,y,w,h = faces[0]
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200,200))
            filename = os.path.join(person_dir, f"{name}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg")
            cv2.imwrite(filename, face_img)
            count += 1
            print(f"Saved {filename} ({count})")

cam.release()
cv2.destroyAllWindows()
