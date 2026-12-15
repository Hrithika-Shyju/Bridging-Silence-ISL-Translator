import cv2
import pickle
import mediapipe as mp
import numpy as np
import time
import os

from deep_translator import GoogleTranslator
from gtts import gTTS
from playsound import playsound

from PIL import ImageFont, ImageDraw, Image

# ==============================
# Load trained model
# ==============================
model_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "isl_model.pkl"
)

with open(model_path, "rb") as f:
    model = pickle.load(f)

# ==============================
# Mediapipe Hands setup
# ==============================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)
mp_drawing = mp.solutions.drawing_utils

# ==============================
# Translator
# ==============================
translator = GoogleTranslator(source='en', target='ml')

# ==============================
# Global variables
# ==============================
sentence = ""
last_sign = None
same_sign_counter = 0
last_spoken_time = time.time()
last_detection_time = time.time()   # 🔥 NEW
malayalam_text_display = ""

# ==============================
# Generator function
# ==============================
def generate_frames():
    global sentence, last_sign, same_sign_counter
    global last_spoken_time, malayalam_text_display, last_detection_time

    cap = cv2.VideoCapture(0)

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            sign_label = None

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])

                    X = np.array(landmarks).reshape(1, -1)
                    sign_label = model.predict(X)[0]

                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

            # ==============================
            # Sentence logic
            # ==============================
            if sign_label is not None:

                last_detection_time = time.time()  # 🔥 update

                if sign_label == last_sign:
                    same_sign_counter += 1
                else:
                    same_sign_counter = 0

                if same_sign_counter == 30:
                    if sign_label == "space":
                        sentence += " "
                    else:
                        sentence += sign_label
                    same_sign_counter = 0

                last_sign = sign_label
                last_spoken_time = time.time()

            else:
                # 🔥 AUTO SPACE
                if time.time() - last_detection_time > 2:
                    if sentence and not sentence.endswith(" "):
                        sentence += " "
                    last_detection_time = time.time()

                if time.time() - last_spoken_time > 3 and sentence.strip():
                    malayalam_text_display = translator.translate(sentence)

                    tts = gTTS(text=malayalam_text_display, lang="ml")
                    tts.save("malayalam.mp3")
                    playsound("malayalam.mp3")
                    os.remove("malayalam.mp3")

                    sentence = ""
                    last_spoken_time = time.time()

            # ==============================
            # Display
            # ==============================
            cv2.putText(
                frame,
                f"Current: {sign_label}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Sentence: {sentence}",
                (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 0, 0),
                2
            )

            if malayalam_text_display:
                frame_pil = Image.fromarray(frame)
                draw = ImageDraw.Draw(frame_pil)
                font = ImageFont.truetype(
                    "C:/Windows/Fonts/Nirmala.ttc",
                    32,
                    index=1
                )

                draw.text(
                    (10, 130),
                    f"Malayalam: {malayalam_text_display}",
                    font=font,
                    fill=(255, 100, 0)
                )

                frame = np.array(frame_pil)

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                frame +
                b'\r\n'
            )

    finally:
        cap.release()
        cv2.destroyAllWindows()