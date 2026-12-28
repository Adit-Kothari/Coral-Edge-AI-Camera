import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened")
    exit()

while True:
    ok, frame = cap.read()

    if not ok:
        print("Could not read frame")
        break

    cv2.imshow("Laptop Webcam", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()