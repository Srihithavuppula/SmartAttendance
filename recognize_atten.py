import cv2
import pandas as pd
from datetime import datetime
import os

def mark_attendance():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("trainer/trainer.yml")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    os.makedirs("attendance", exist_ok=True)
    file = "attendance/attendance.csv"

    if not os.path.exists(file):
        pd.DataFrame(columns=["ID","Date","Time"]).to_csv(file, index=False)

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    while True:
        ret, frame = cam.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x,y,w,h) in faces:
            id_, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 70:
                now = datetime.now()
                date = now.strftime("%Y-%m-%d")
                time = now.strftime("%H:%M:%S")

                df = pd.read_csv(file)
                if not ((df["ID"]==id_) & (df["Date"]==date)).any():
                    df.loc[len(df)] = [id_, date, time]
                    df.to_csv(file, index=False)

                cv2.putText(frame, f"ID:{id_}", (x,y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    mark_attendance()
