
import time
import datetime
from threading import Thread
from playsound import playsound  # для сигнала тревоги
import smtplib
from email.message import EmailMessage
import cv2 as cv
from deepface import DeepFace

# ------------------------------
# Global variables
# ------------------------------
CheckFlag = True
faceResults = []  # список найденных лиц

# ------------------------------
# Database of people
# ------------------------------
people = {
    "Myktybek": cv.imread("./Media/Myktybek.png"),
    "Aidin": cv.imread("./Media/Aidin1.png"),
    "Emir" : cv.imread("./Media/Emir.png"),
}

cap = cv.VideoCapture(0)

# ------------------------------
# Unknown face timer
# ------------------------------
unknown_detected = False
unknown_start_time = None

# ------------------------------
# Known face timer
# ------------------------------
known_face_timer = {}  # словарь: имя → время появления

# ------------------------------
# Email settings
# ------------------------------
EMAIL_ADDRESS = "myktybekabdykaiymov@gmail.com"
EMAIL_PASSWORD = "xnmn xhnx vvgn rfko"
TO_EMAIL = "mykysini456@gmail.com"

def send_email_alert(image_path):
    """Отправка email при обнаружении неизвестного лица"""
    msg = EmailMessage()
    msg['Subject'] = 'Alert! Unknown face detected'
    msg['From'] = EMAIL_ADDRESS
    msg['To'] = TO_EMAIL
    msg.set_content('An unknown person was detected. See attached image.')

    # Прикрепляем фото
    with open(image_path, 'rb') as f:
        img_data = f.read()
        msg.add_attachment(img_data, maintype='image', subtype='png', filename=image_path)

    # Отправка через SMTP
    try:
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            smtp.send_message(msg)
        print(f"[EMAIL SENT] Alert email sent with {image_path}")
    except Exception as e:
        print(f"[EMAIL ERROR] {e}")

# ------------------------------
# Function for face recognition
# ------------------------------
def checkFaces(frame):
    """
    Проверяет кадр на наличие лиц из базы people.
    """
    global CheckFlag
    global faceResults

    tempResults = []

    for name, img in people.items():
        try:
            result = DeepFace.verify(frame, img)
            if result['verified']:
                # сохраняем имя и координаты лица
                tempResults.append((name, result['facial_areas']['img1']))
        except Exception as e:
            continue

    faceResults = tempResults
    CheckFlag = True

# ------------------------------
# FPS calculation
# ------------------------------
timer = time.time()
imageCounter = 0
FPS = 0

# ------------------------------
# Main loop
# ------------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Запускаем поток для распознавания лиц
    if CheckFlag:
        Thread(target=checkFaces, args=(frame.copy(),)).start()
        CheckFlag = False

    current_time = time.time()

    # ------------------------------
    # Известные лица
    # ------------------------------
    if faceResults:
        unknown_detected = False
        unknown_start_time = None

        for face in faceResults:
            name, rect = face
            x, y, w, h = rect['x'], rect['y'], rect['w'], rect['h']

            # rectangle вокруг лица
            cv.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv.putText(frame, name, (x, y-10), cv.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2)
            cv.putText(frame, f"x:{x},y:{y}", (x, y+h+20), cv.FONT_HERSHEY_DUPLEX, 0.5, (255, 0, 0), 1)

            # ------------------------------
            # Логика 5 секунд для известного лица
            # ------------------------------
            if name not in known_face_timer:
                known_face_timer[name] = current_time
            else:
                if current_time - known_face_timer[name] >= 5:
                    print(f"Welcome, {name}!")
                    cv.putText(frame, f"Welcome, {name}!", (50, 300),
                               cv.FONT_HERSHEY_DUPLEX, 2, (0, 255, 0), 3)
                    cv.imshow("Multi Face Recognition", frame)
                    cv.waitKey(3000)
                    cap.release()
                    cv.destroyAllWindows()
                    exit(0)

        # Удаляем таймеры для лиц, которых больше нет в кадре
        for k in list(known_face_timer.keys()):
            if k not in [f[0] for f in faceResults]:
                del known_face_timer[k]

        cv.putText(frame, "Face Match", (0, 690), cv.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 3)
        cv.rectangle(frame, (0,698), (300,698), color=(0,0,255), thickness=2)

    # ------------------------------
    # Неизвестные лица
    # ------------------------------
    else:
        cv.putText(frame, "Unknown Face!", (0, 690), cv.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 3)

        if not unknown_detected:
            unknown_detected = True
            unknown_start_time = current_time
        else:
            if current_time - unknown_start_time >= 5:
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"Unknown_{timestamp}.png"
                cv.imwrite(filename, frame)
                print(f"[ALERT] Unknown face captured: {filename}")

                # Сигнал тревоги (звук)
                Thread(target=playsound, args=("Alarm.wav",), daemon=True).start()

                # Отправка email
                Thread(target=send_email_alert, args=(filename,), daemon=True).start()

                # Сбрасываем таймер
                unknown_start_time = current_time

    # ------------------------------
    # Отображение времени и FPS
    # ------------------------------
    cv.putText(frame, f"{datetime.datetime.utcnow()}", (0, 715), cv.FONT_HERSHEY_DUPLEX, 0.6, (0,0,255), 1)

    imageCounter += 1
    if current_time - timer > 1:
        FPS = imageCounter / (current_time - timer)
        imageCounter = 0
        timer = current_time
    cv.putText(frame, f"FPS:{FPS:.1f}", (0, 20), cv.FONT_HERSHEY_DUPLEX, 0.6, (0,0,255), 1)

    # resize frame for display
    frame = cv.resize(frame, (920, 640))
    cv.imshow("Multi Face Recognition", frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# ------------------------------
# Clean up
# ------------------------------
cap.release()
cv.destroyAllWindows()
