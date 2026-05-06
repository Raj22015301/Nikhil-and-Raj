import cv2
import numpy as np

cap = cv2.VideoCapture("Testing.mp4")
# cap = cv2.VideoCapture(0)


fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 30

beam_status = "STAY HIGH"
no_light_counter = 0
paused = False

# 🔧 TUNE THESE
AREA_STRONG = 1500
AREA_MEDIUM = 800
BRIGHTNESS_STRONG = 210
RECOVERY_FRAMES = 20

print("[i] P pause | S save | Q quit")

while True:

    if not paused:
        ret, frame = cap.read()
        if not ret:
            break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

    strong_count = 0  # 🔥 count strong detections

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if 30 < area < 8000:
            x, y, w, h = cv2.boundingRect(cnt)

            # 🔥 CENTER FILTER
            center_x = frame.shape[1] // 2
            if abs((x + w//2) - center_x) > frame.shape[1] * 0.35:
                continue

            roi = gray[y:y+h, x:x+w]
            brightness = int(np.mean(roi))

            # draw box
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, f"A:{int(area)} B:{brightness}",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0,255,255),
                        2)

            # 🔥 STRONG LIGHT CONDITION
            if area > AREA_STRONG or (area > AREA_MEDIUM and brightness > BRIGHTNESS_STRONG):
                strong_count += 1

    # 🔥 FINAL DECISION
    if strong_count >= 2:   # require 2 lights (pair)
        beam_status = "TURN LOW"
        no_light_counter = 0
    else:
        no_light_counter += 1
        if no_light_counter > RECOVERY_FRAMES:
            beam_status = "STAY HIGH"

    # display
    color = (0,0,255) if beam_status == "TURN LOW" else (0,255,0)
    cv2.putText(frame, beam_status, (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 2, color, 5)

    cv2.imshow("Final Frame", frame)

    key = cv2.waitKey(delay) & 0xFF

    if key == ord('p'):
        paused = not paused
    elif key == ord('s'):
        cv2.imwrite("saved_frame.jpg", frame)
        print("[i] saved")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()