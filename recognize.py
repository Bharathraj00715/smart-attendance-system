import cv2
import os
import csv
from datetime import datetime

# Load trained model
model = cv2.face.LBPHFaceRecognizer_create()
model.read("encodings/model.xml")

# Load dataset labels
data_path = "dataset"
people = os.listdir(data_path)

# Attendance file
attendance_file = "attendance/attendance.csv"

# Create attendance folder if not exists
if not os.path.exists("attendance"):
    os.makedirs("attendance")

# Create CSV file if not exists
if not os.path.exists(attendance_file):
    with open(attendance_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", "Time"])

marked = []
stop = False   # 🔥 control flag

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret or stop:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Face detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        label, confidence = model.predict(face)

        print("Confidence:", confidence)  # DEBUG

        if confidence < 100:
            name = people[label]

            if name not in marked:
                marked.append(name)

                time_now = datetime.now().strftime("%H:%M:%S")

                with open(attendance_file, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([name, time_now])

                print(f"Marked attendance for {name} ✅")

                stop = True   # 🔥 STOP CAMERA AFTER MARK
                break

        else:
            name = "Unknown"

        # Display name
        cv2.putText(frame, name, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()