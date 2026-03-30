
#facedetector - A simple face detection application using OpenCV's Haar Cascade classifier.
import sys
import cv2

CASCADE_PATH = "haarcascade_frontalface_default.xml"

def main():
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        print(f"Failed to load cascade at {CASCADE_PATH}", file=sys.stderr)
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera", file=sys.stderr)
        sys.exit(1)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame", file=sys.stderr)
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0,0,255), 2)

        cv2.imshow('Face Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
