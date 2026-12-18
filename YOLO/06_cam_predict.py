from ultralytics import YOLO

model = YOLO('yolo26n.pt')

results = model.predict(
    source=0, # 기본카메라(간혹 1도 있음)
    conf=0.5,   # 확신도
    show=True,  # 별도의 창으로 보여줄지 여부
    save=False, # 결과 저장 여부
    exist_ok=True,   # result 폴더 덮어쓰기 여부
    imgsz=[480,640],    # 보여줄 이미지 크기 조정
    verbose=False,      # 프레임 로그 출력 여부
    stream=True         # 스트림 실행 여부(실시간 송출)
)

for r in results:
    boxes = r.boxes
    print(f'탐지정보 : {boxes}')