import cv2
from ultralytics import YOLO
from datetime import datetime
import os

# opencv, yolo 호출
cap = cv2.VideoCapture(0)
model = YOLO('yolo26n.pt')
save_path = 'C:/img'

if not os.path.isdir(save_path):
    print(f'{save_path} 경로 폴더 없음, 생성 시작')
    os.makedirs(save_path)

if not cap.isOpened():
    print('비디오에 이상이 있습니다.')
    exit()

i = 0
while True:
    i += 1 # i=i+1

    success, frame = cap.read()

    if not success:
        print('카메라에 문제가 생겼습니다.')
        break

    # YOLO 를 이용해서 사람을 탐지
    results = model.predict(
        frame,
        conf=0.5,
        show=False,
        verbose=False,
        classes=[0]
    )

    # 사람이 탐지되면 print() 로  '사람이 나타났다' 를 출력
    if len(results[0].boxes.xyxy.tolist()) > 0:
        if i%60==0:
            now = datetime.now()
            print(now)
            formatted_now = now.strftime("%Y_%m_%d_%H%M%S")
            file_name = f'{save_path}/{formatted_now}.jpg'
            cv2.imwrite(file_name,frame) # 파일명, 저장할 frame
            print('사람 감지, 캡처됨')


    # YOLO 가 탐지한 화면을 보여주기
    cv2.imshow('YOLO CCTV',results[0].plot())

    if cv2.waitKey(1) & 0xff == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()