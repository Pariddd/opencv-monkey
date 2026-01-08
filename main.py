import cv2
import mediapipe as mp
import math

def load_img(path):
    img = cv2.imread(path)
    return cv2.resize(img, (640, 480))

img_idle  = load_img("img_idle.jpeg")
img_one   = load_img("img_one.jpeg")
img_thumb = load_img("img_thumb.jpeg")
img_think = load_img("img_think.jpecg")

mp_hands = mp.solutions.hands
mp_face  = mp.solutions.face_mesh
mp_draw  = mp.solutions.drawing_utils

hands = mp_hands.Hands(min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)
face  = mp_face.FaceMesh(min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)

def fingers_up(hand):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    fingers.append(hand.landmark[4].x < hand.landmark[3].x)

    for i in range(1, 5):
        fingers.append(
            hand.landmark[tips[i]].y <
            hand.landmark[tips[i] - 2].y
        )
    return fingers

def distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def is_thumb_up(hand):
    thumb_tip = hand.landmark[4]
    thumb_ip  = hand.landmark[3]

    thumb_up = thumb_tip.y < thumb_ip.y

    fingers_closed = (
        hand.landmark[8].y  > hand.landmark[6].y and
        hand.landmark[12].y > hand.landmark[10].y and
        hand.landmark[16].y > hand.landmark[14].y and
        hand.landmark[20].y > hand.landmark[18].y
    )

    return thumb_up and fingers_closed

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (640, 480))
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result_hand = hands.process(rgb)
    result_face = face.process(rgb)

    output_img = img_idle

    if result_hand.multi_hand_landmarks:
        hand = result_hand.multi_hand_landmarks[0]
        finger_state = fingers_up(hand)

        if is_thumb_up(hand):
            output_img = img_thumb

        elif finger_state == [0, 1, 0, 0, 0]:
            output_img = img_one

        mp_draw.draw_landmarks(
            frame, hand, mp_hands.HAND_CONNECTIONS
        )

    if result_hand.multi_hand_landmarks and result_face.multi_face_landmarks:
        index_tip = result_hand.multi_hand_landmarks[0].landmark[8]
        mouth     = result_face.multi_face_landmarks[0].landmark[13]

        if distance(index_tip, mouth) < 0.05:
            output_img = img_think


    combined = cv2.hconcat([frame, output_img])
    cv2.imshow("Gesture Image Project", combined)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
