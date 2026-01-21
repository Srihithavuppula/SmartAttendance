import cv2
import numpy as np
import os

def train_model():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    faces = []
    ids = []

    if not os.path.exists("dataset"):
        print("Dataset folder not found")
        return

    for folder in os.listdir("dataset"):
        folder_path = os.path.join("dataset", folder)

        if not os.path.isdir(folder_path):
            continue

        try:
            user_id = int(folder.split("_")[-1])
        except:
            continue

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if gray is None:
                continue

            detected = detector.detectMultiScale(gray)

            for (x, y, w, h) in detected:
                faces.append(gray[y:y+h, x:x+w])
                ids.append(user_id)

    if len(faces) == 0:
        print("No faces found for training")
        return

    os.makedirs("trainer", exist_ok=True)
    recognizer.train(faces, np.array(ids))
    recognizer.save("trainer/trainer.yml")

    print("Model trained successfully")

if __name__ == "__main__":
    train_model()
