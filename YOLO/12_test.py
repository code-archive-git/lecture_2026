import cv2
from ultralytics import YOLO

cap = cv2.VideoCapture(0)
model = YOLO('runs/detect/train/weights/best.pt')

while True:
    su,fr = cap.read()
    if not su:
        print('frame 종료')
        break

    results = model.predict(
        fr,
        conf=0.1,
        imgsz=[480,640],
        show=False,
        verbose=False,
        classes=[0]
    )
    boxes = results[0].boxes
    print(boxes)
    cv2.imshow('mic',results[0].plot())

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()