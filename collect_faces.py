from pathlib import Path
import re
import cv2

DATASET_DIR = Path(__file__).resolve().parent / "dataset"
SAMPLES_TO_COLLECT = 100
FACE_SIZE = (200, 200)


def main():
    name = input("Enter person's name (letters/numbers/spaces): ").strip()
    if not name:
        print("Name cannot be empty.")
        return

    # Keep folder names safe on Windows.
    folder_name = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    person_dir = DATASET_DIR / folder_name
    person_dir.mkdir(parents=True, exist_ok=True)

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        print("Could not load OpenCV Haar Cascade:", cascade_path)
        return

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Windows webcam
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Cannot open webcam. Close other camera apps and check camera permissions.")
        return

    existing = len(list(person_dir.glob("*.jpg")))
    count = existing
    print(f"Collecting face images for {name}. Look at the camera and move your head slightly.")
    print("Press Q to stop. Aim for at least 50-100 clear images per person.")

    try:
        while count < SAMPLES_TO_COLLECT:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                if count < SAMPLES_TO_COLLECT:
                    face = gray[y:y + h, x:x + w]
                    face = cv2.resize(face, FACE_SIZE)
                    count += 1
                    cv2.imwrite(str(person_dir / f"{count:04d}.jpg"), face)
                cv2.putText(frame, f"Samples: {count}/{SAMPLES_TO_COLLECT}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                break  # one face per frame; register one person at a time

            cv2.imshow("Face collection - press Q to stop", frame)
            if cv2.waitKey(100) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Saved {count} image(s) in: {person_dir}")
    print("Repeat this script for each person, using a different name.")


if __name__ == "__main__":
    main()
