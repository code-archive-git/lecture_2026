from ultralytics import YOLO
from pathlib import Path
# 모델 로드
model = YOLO('yolo26n.pt')

# 예측
base_dir = Path(__file__).resolve().parent # 현재 파일이 있는 위치의 부모(YOLO)
target_path = (base_dir / "./sample.mp4").resolve() # 로 부터 상대경로 사용
print(target_path)

results = model.predict(
    source=target_path, # 예측할 영상
    conf=0.5,   # 표시할 확신도 기준
    show=True,  # 별도의 창으로 보여줄지 여부
    save=False, # 탐지내용 저장 여부
    exist_ok=True,  # result 폴더 덮어쓰기 여부
    verbose=False,   # 프레임 로그 출력 여부
    imgsz=[480,640], # 이미지 크기 조정
    stream=True # 스트림 형식으로 프레임을 받아 온다.
)


# stream -> 전체 데이터중 일부분을 읽어와서 실시간적으로 전달
# 실시간 동영상이나 문자 송출에 사용
# 다만 송출이 끝나기전에 프로그램이 종료되며 안된다.
# 그래서 송총하는 동안에 아래 for 문처럼 프로그램이 끝나지 않게 붙잡고 있어야 한다.

for result in results:
    boxes = result.boxes
    print(f'탐지정보 : {boxes}')