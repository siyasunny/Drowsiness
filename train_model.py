import cv2
import winsound
import threading

# Load Haar Cascade files
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
mouth_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_smile.xml"
)

# Open webcam
cap = cv2.VideoCapture(0)

# Variables
yawn_frames = 0
ALERT_THRESHOLD = 15
alarm_on = False

# Alarm sound function
def play_alarm():
    winsound.Beep(2000, 1000)  # Frequency, Duration

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.3, minNeighbors=5
    )

    for (x, y, w, h) in faces:
        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

        roi_gray = gray[y:y+h, x:x+w]

        # Detect mouth (smile cascade also works for open mouth)
        mouths = mouth_cascade.detectMultiScale(
            roi_gray, scaleFactor=1.7, minNeighbors=20
        )

        if len(mouths) > 0:
            yawn_frames += 1
            cv2.putText(
                frame, "Yawning Detected",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 0, 255), 2
            )

            for (mx, my, mw, mh) in mouths:
                cv2.rectangle(
                    frame,
                    (x + mx, y + my),
                    (x + mx + mw, y + my + mh),
                    (0, 255, 0), 2
                )
        else:
            yawn_frames = 0
            alarm_on = False

        # Drowsiness alert
        if yawn_frames > ALERT_THRESHOLD:
            cv2.putText(
                frame, "DROWSINESS ALERT!",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 0, 255), 3
            )

            if not alarm_on:
                alarm_on = True
                threading.Thread(
                    target=play_alarm, daemon=True
                ).start()

    cv2.imshow("Drowsiness Detection (Yawning)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
