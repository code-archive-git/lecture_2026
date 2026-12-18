import cv2
from ultralytics import YOLO
from pathlib import Path

print(f'open CV : {cv2.__version__}')

video_path = Path(__file__).resolve().parent/"sample.mp4"
cap = cv2.VideoCapture(video_path)
model = YOLO('yolo26n.pt')

if not cap.isOpened():
    print('비디오에 문제가 있습니다.')
    exit()

while True:

    success,frame = cap.read()
    if not success:
        print('더이상 읽어올 프레임이 없습니다.')
        break

    results = model.track(
        frame,
        conf=0.5,
        imgsz=[480,640],
        show=False,
        verbose=False,
        classes=[0,2],
        persist=True # 이전 프레임의 객체 ID 를 기억하여 부드럽게 추적
    )
    print(results[0].boxes)
    # results = model.predict(
    #     frame,
    #     conf=0.5,
    #     imgsz=[480,640],
    #     show=False,
    #     verbose=False,
    #     classes=[0,2]
    # )

    ano_frame = results[0].plot()
    resize_frame = cv2.resize(ano_frame,(480,640))
    cv2.imshow("video capture",resize_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()