import cv2
from ultralytics import YOLO
from pathlib import Path

# YOLO 모델 호출
model = YOLO('yolo26n.pt')

# open cv 버전 확인
print(f'open CV : {cv2.__version__}')

# 현재 py 기준->경로로 풀어냄-> 그 경로의 상단
file_path = Path(__file__).resolve().parent / "sample.mp4"
print(file_path)
cap = cv2.VideoCapture(file_path)

# 파일에 이상이 있을경우 종료
if not cap.isOpened():
    print('비디오에 이상이 있습니다.')
    exit()

while True:
    # 영상에서 한장씩 프레임을 읽어온다.(success 는 성공 여부)
    success,frame = cap.read()

    # 동영상이 모두 재생되었거나, 카메라가 꺼졌을 경우 while 문 종료
    if not success:
        print('더이상 읽을 프레임이 없습니다.')
        break

    # YOLO 를 이용해 예측
    results = model.predict(
        frame,  # opencv 에서 읽어온 frame
        conf=0.5,
        imgsz=[480,640],
        show=False,
        verbose=False,
        classes=[0,2] # 탐지하고 싶은 클래스 명시
    )

    # YOLO 가 그런 프레임을 가져와서 opencv  화면에 그린다.
    annotated_frame = results[0].plot()
    resize_frame = cv2.resize(annotated_frame,(480,640)) # 실제이미지를 줄인다.
    cv2.imshow("YOLO 동영상 추적",resize_frame)

    # 1/1000초 마다 체크하여 q키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 카메라를 놔주고
cap.release()
# 창은 닫는다.
cv2.destroyAllWindows()