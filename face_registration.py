import argparse
import re
from pathlib import Path

import cv2


BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "data" / "faces"


def clean_student_name(name):
    cleaned = re.sub(r"[^\w\s-]", "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        raise ValueError("Student name cannot be empty.")
    return cleaned


def next_image_index(folder):
    indexes = []
    for image_path in folder.glob("*.jpg"):
        try:
            indexes.append(int(image_path.stem))
        except ValueError:
            continue
    return max(indexes, default=-1) + 1


def parse_args():
    parser = argparse.ArgumentParser(description="Capture face samples for a student.")
    parser.add_argument("--name", help="Student name to register.")
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of face images to capture.",
    )
    args = parser.parse_args()

    if not args.name:
        args.name = input("Enter Student Name: ")

    args.name = clean_student_name(args.name)
    args.samples = max(1, args.samples)
    return args


def main():
    args = parse_args()

    save_path = FACES_DIR / args.name
    save_path.mkdir(parents=True, exist_ok=True)
    start_index = next_image_index(save_path)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    if face_cascade.empty():
        raise RuntimeError("OpenCV Haar cascade failed to load.")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera.")

    count = 0

    print(f"Capturing face images for {args.name}...")
    print("Look in different directions. Press Q to stop.")

    while count < args.samples:
        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5,
        )

        for (x, y, w, h) in faces:
            face = frame[y : y + h, x : x + w]
            face = cv2.resize(face, (128, 128))

            image_path = save_path / f"{start_index + count}.jpg"
            cv2.imwrite(str(image_path), face)

            count += 1

            cv2.rectangle(frame, (x, y), (x + w, y + h), (15, 118, 110), 2)
            cv2.putText(
                frame,
                f"{args.name}: {count}/{args.samples}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (15, 118, 110),
                2,
            )

            if count >= args.samples:
                break

        cv2.imshow("Face Registration", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"{count} face images saved in {save_path}.")


if __name__ == "__main__":
    main()
