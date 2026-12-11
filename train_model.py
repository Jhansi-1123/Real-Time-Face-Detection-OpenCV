from pathlib import Path
import json
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
TRAINER_DIR = BASE_DIR / "trainer"
MODEL_PATH = TRAINER_DIR / "face_model.yml"
LABELS_PATH = TRAINER_DIR / "labels.json"
FACE_SIZE = (200, 200)


def main():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        print("LBPH is unavailable. Install opencv-contrib-python, not opencv-python.")
        return
    if not DATASET_DIR.exists():
        print("Dataset folder is missing. Run collect_faces.py first.")
        return

    person_dirs = sorted(p for p in DATASET_DIR.iterdir() if p.is_dir())
    if not person_dirs:
        print("No registered people found. Run collect_faces.py first.")
        return

    images, labels = [], []
    label_names = {}
    next_label = 0
    for person_dir in person_dirs:
        files = sorted(person_dir.glob("*.jpg")) + sorted(person_dir.glob("*.png"))
        person_images = []
        for image_path in files:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            image = cv2.resize(image, FACE_SIZE)
            person_images.append(image)
        if not person_images:
            continue
        label_names[str(next_label)] = person_dir.name.replace("_", " ")
        images.extend(person_images)
        labels.extend([next_label] * len(person_images))
        print(f"Loaded {len(person_images)} image(s) for {label_names[str(next_label)]}")
        next_label += 1

    if not images or len(label_names) == 0:
        print("No readable face images found in dataset.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(images, np.array(labels, dtype=np.int32))
    TRAINER_DIR.mkdir(parents=True, exist_ok=True)
    recognizer.write(str(MODEL_PATH))
    LABELS_PATH.write_text(json.dumps(label_names, indent=2), encoding="utf-8")
    print(f"Training complete. Model saved to: {MODEL_PATH}")
    print(f"Labels saved to: {LABELS_PATH}")
    print("Next run: python recognize_faces.py")


if __name__ == "__main__":
    main()
