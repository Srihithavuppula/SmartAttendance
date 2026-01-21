import cv2
import os
from train_model import train_model

def capture_faces():
    face_detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        print("Camera error")
        return

    user_id = input("Enter User ID: ")
    user_name = input("Enter User Name: ")

    dataset_path = f"dataset/{user_name}_{user_id}"
    os.makedirs(dataset_path, exist_ok=True)

    count = 0

    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            cv2.imwrite(f"{dataset_path}/{count}.jpg", gray[y:y+h, x:x+w])
            cv2.rectangle(img, (x,y), (x+w,y+h), (255,0,0), 2)

        cv2.imshow("Capturing Faces", img)

        if cv2.waitKey(1) & 0xFF == ord('q') or count >= 50:
            break

    cam.release()
    cv2.destroyAllWindows()

    print("Face capture completed")
    print("Training model automatically...")
    train_model()
    print("Model updated successfully")

if __name__ == "__main__":
    capture_faces()
