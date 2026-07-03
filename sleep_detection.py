import cv2
import mediapipe as mp
from scipy.spatial import distance
import winsound
import time
import warnings
warnings.filterwarnings("ignore")
# LEFT EYE LANDMARKS
LEFT_EYE = [33, 160, 158, 133, 153, 144]

# EAR FUNCTION
def eye_aspect_ratio(landmarks, eye_points, w, h):

    p1 = landmarks[eye_points[0]]
    p2 = landmarks[eye_points[1]]
    p3 = landmarks[eye_points[2]]
    p4 = landmarks[eye_points[3]]
    p5 = landmarks[eye_points[4]]
    p6 = landmarks[eye_points[5]]

    p1 = (int(p1.x * w), int(p1.y * h))
    p2 = (int(p2.x * w), int(p2.y * h))
    p3 = (int(p3.x * w), int(p3.y * h))
    p4 = (int(p4.x * w), int(p4.y * h))
    p5 = (int(p5.x * w), int(p5.y * h))
    p6 = (int(p6.x * w), int(p6.y * h))

    vertical1 = distance.euclidean(p2, p5)
    vertical2 = distance.euclidean(p3, p6)
    horizontal = distance.euclidean(p1, p4)

    if horizontal == 0:
        return 0

    return (vertical1 + vertical2) / (2.0 * horizontal)


# MEDIAPIPE FACE MESH
mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# CAMERA
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

print("Camera opened:", camera.isOpened())

if not camera.isOpened():
    print("Cannot open camera")
    exit()

# VARIABLES
closed_start_time = None

sleep_events = 0
blink_count = 0

eye_closed = False
sleep_recorded = False

last_alarm_time = 0

study_start_time = time.time()

while True:

    success, frame = camera.read()

    if not success or frame is None:
        print("Frame read failed")
        time.sleep(0.1)
        continue

    frame = cv2.resize(frame, (640, 480))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_mesh.process(rgb)

    status = "NO FACE"

    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]

        h, w, _ = frame.shape

        ear = eye_aspect_ratio(
            face_landmarks.landmark,
            LEFT_EYE,
            w,
            h
        )

        status = "AWAKE"

        # EAR DISPLAY
        cv2.putText(
            frame,
            f"EAR: {ear:.3f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # EYES CLOSED
        if ear < 0.42:

            status = "EYES CLOSED"

            if not eye_closed:
                eye_closed = True

            if closed_start_time is None:
                closed_start_time = time.time()

            closed_duration = time.time() - closed_start_time

            cv2.putText(
                frame,
                f"Closed: {closed_duration:.1f}s",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            # SLEEP ALERT
            if closed_duration > 3:

                status = "SLEEP ALERT"

                if not sleep_recorded:
                    sleep_events += 1
                    sleep_recorded = True

                cv2.putText(
                    frame,
                    "SLEEP ALERT!",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )

                current_time = time.time()

                # Repeat alarm every 2 seconds
                if current_time - last_alarm_time > 2:

                    winsound.Beep(2500, 500)

                    last_alarm_time = current_time

        else:

            # Blink Count
            if eye_closed:
                blink_count += 1

            eye_closed = False
            closed_start_time = None
            sleep_recorded = False

    # STATUS
    cv2.putText(
        frame,
        f"Status: {status}",
        (20, 170),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # STUDY TIMER
    elapsed_time = int(time.time() - study_start_time)

    hours = elapsed_time // 3600
    minutes = (elapsed_time % 3600) // 60
    seconds = elapsed_time % 60

    cv2.putText(
        frame,
        f"Study Time: {hours:02}:{minutes:02}:{seconds:02}",
        (20, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # BLINK COUNTER
    cv2.putText(
        frame,
        f"Blinks: {blink_count}",
        (20, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # SLEEP EVENTS
    cv2.putText(
        frame,
        f"Sleep Events: {sleep_events}",
        (20, 290),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # FOCUS SCORE
    focus_score = max(0, 100 - (sleep_events * 15))

    cv2.putText(
        frame,
        f"Focus Score: {focus_score}%",
        (20, 330),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("AI Study Focus Monitor", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

camera.release()
cv2.destroyAllWindows()