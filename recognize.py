import cv2, pickle, sqlite3, os
from datetime import datetime, date

model_dir = "models"
db_file = "attendance.db"
os.makedirs(model_dir, exist_ok=True)

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(os.path.join(model_dir, "trainer.yml"))

with open(os.path.join(model_dir, "labels.pickle"), "rb") as f:
    labels = pickle.load(f)
id_to_name = {v:k for k,v in labels.items()}

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Database setup
conn = sqlite3.connect(db_file, check_same_thread=False)
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT,
                datetime TEXT,
                date TEXT
            )''')
conn.commit()

def mark_attendance(name):
    today_str = date.today().isoformat()
    c.execute("SELECT * FROM attendance WHERE student_name=? AND date=?", (name, today_str))
    if c.fetchone() is None:
        now = datetime.now().isoformat(timespec='seconds')
        c.execute("INSERT INTO attendance (student_name, datetime, date) VALUES (?, ?, ?)", (name, now, today_str))
        conn.commit()
        print(f"Marked attendance for {name} at {now}")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5)
    for (x,y,w,h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (200,200))
        id_, conf = recognizer.predict(roi)
        if conf < 70:
            name = id_to_name.get(id_, "Unknown")
            mark_attendance(name)
            cv2.putText(frame, name, (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        else:
            cv2.putText(frame, "Unknown", (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
    cv2.imshow("Recognizing...", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
conn.close()
