import cv2
import mediapipe as mp
import numpy as np


# Load hand template
template = cv2.imread('hand_template.png', cv2.IMREAD_UNCHANGED)
template_h, template_w = template.shape[:2]

# Load video
video = cv2.VideoCapture('yichicma.mp4')
playing_video = False

# Start webcam
cap = cv2.VideoCapture(0)

# FULLSCREEN
cv2.namedWindow("Hand Scanner", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Hand Scanner", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

SCREEN_W = 1920
SCREEN_H = 1080

# MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=4,
    min_detection_confidence=0.7
)

# ===============================================
# OVERLAY TRANSPARAN
# ===============================================
def overlay_image_alpha(img, overlay, pos):
    x, y = pos
    h, w = img.shape[:2]
    h_ol, w_ol = overlay.shape[:2]

    if x + w_ol > w:
        w_ol = w - x
        overlay = overlay[:, :w_ol]

    if y + h_ol > h:
        h_ol = h - y
        overlay = overlay[:h_ol, :]

    if overlay.shape[2] == 4:
        b, g, r, a = cv2.split(overlay)
        alpha = a / 255.0
    else:
        b, g, r = cv2.split(overlay)
        alpha = np.ones((h_ol, w_ol), dtype=float)

    for c, channel in enumerate([b, g, r]):
        img[y:y+h_ol, x:x+w_ol, c] = (
            alpha * channel + (1 - alpha) * img[y:y+h_ol, x:x+w_ol, c]
        )

# ===============================================
# MAIN LOOP
# ===============================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (SCREEN_W, SCREEN_H))
    h, w, _ = frame.shape

    # SCALE TEMPLATE
    scale = 0.45
    new_tw = int(template_w * scale)
    new_th = int(template_h * scale)
    new_template = cv2.resize(template, (new_tw, new_th))

    # POSISI TEMPLATE (bawah)
    row_y = int(h * 0.62)

    pos_left  = (int(w * 0.25 - new_tw // 2), row_y)
    pos_mid   = (int(w * 0.50 - new_tw // 2), row_y)
    pos_right = (int(w * 0.75 - new_tw // 2), row_y)

    # Draw templates
    overlay_image_alpha(frame, new_template, pos_left)
    overlay_image_alpha(frame, new_template, pos_mid)
    overlay_image_alpha(frame, new_template, pos_right)

    # HAND DETECTION
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    # 3 tangan
    left_ok = False
    mid_ok = False
    right_ok = False

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            palm_x = int(hand.landmark[9].x * w)
            palm_y = int(hand.landmark[9].y * h)

            if pos_left[0] < palm_x < pos_left[0] + new_tw and pos_left[1] < palm_y < pos_left[1] + new_th:
                left_ok = True

            if pos_mid[0] < palm_x < pos_mid[0] + new_tw and pos_mid[1] < palm_y < pos_mid[1] + new_th:
                mid_ok = True

            if pos_right[0] < palm_x < pos_right[0] + new_tw and pos_right[1] < palm_y < pos_right[1] + new_th:
                right_ok = True

    # Trigger hanya jika 3 tangan terdeteksi
    if left_ok and mid_ok and right_ok and not playing_video:
        video.set(cv2.CAP_PROP_POS_FRAMES, 0)
        playing_video = True

    # FULLSCREEN VIDEO, DIRECT REPLACE FRAME
    if playing_video:
        ret_vid, frame_vid = video.read()

        if ret_vid:
            frame = cv2.resize(frame_vid, (SCREEN_W, SCREEN_H))  # langsung replace frame
        else:
            playing_video = False

    cv2.imshow("Hand Scanner", frame)

    if cv2.waitKey(5) == 27:
        break

cap.release()
video.release()
cv2.destroyAllWindows()
