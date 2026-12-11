from pathlib import Path
import json
import cv2

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "trainer" / "face_model.yml"
LABELS_PATH = BASE_DIR / "trainer" / "labels.json"
# LBPH confidence is a distance: LOWER is a better match. Tune this after testing.
CONFIDENCE_THRESHOLD = 70.0
FACE_SIZE = (200, 200)


def main():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        print("Trained model not found. Run collect_faces.py, then train_model.py first.")
        return

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        print("Could not load Haar Cascade:", cascade_path)
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Cannot open webcam. Close other camera apps and check camera permissions.")
        return

    print("Live face recognition started. Press Q to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read webcam frame.")
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            for (x, y, w, h) in faces:
                face = gray[y:y + h, x:x + w]
                face = cv2.resize(face, FACE_SIZE)
                label_id, confidence = recognizer.predict(face)
                if confidence <= CONFIDENCE_THRESHOLD and str(label_id) in labels:
                    name = labels[str(label_id)]
                    color = (0, 200, 0)
                    display = f"{name} ({confidence:.1f})"
                else:
                    name = "Unknown"
                    color = (0, 0, 255)
                    display = f"Unknown ({confidence:.1f})"
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, display, (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Face Recognition - press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
