from flask import Flask, render_template, Response
import cv2
import os
import mysql.connector
from datetime import datetime

app = Flask(__name__)

# 🔥 DB CONNECTION
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="batch777",   # 👉 your MySQL password
    database="attendance_db"
)

cursor = db.cursor()

# 🔥 LOAD MODEL
model = cv2.face.LBPHFaceRecognizer_create()
model.read("encodings/model.xml")

people = os.listdir("dataset")
marked = []

def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        ).detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]

            label, confidence = model.predict(face)

            print("Confidence:", confidence)  # DEBUG

            # 🔥 FIXED THRESHOLD
            if confidence < 200:
                name = people[label]

                print("Detected:", name)  # DEBUG

                if name not in marked:
                    marked.append(name)

                    time_now = datetime.now().strftime("%H:%M:%S")

                    print("Saving to DB:", name, time_now)  # DEBUG

                    cursor.execute(
                        "INSERT INTO attendance (name, time) VALUES (%s, %s)",
                        (name, time_now)
                    )
                    db.commit()

                    print("Saved successfully ✅")

            else:
                name = "Unknown"

            cv2.putText(frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# 🔥 HOME PAGE
@app.route('/')
def index():
    cursor.execute("SELECT * FROM attendance ORDER BY id DESC")
    data = cursor.fetchall()
    return render_template("index.html", data=data)


# 🔥 VIDEO STREAM
@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)