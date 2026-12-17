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
    verbose=False   # 프레임 로그 출력 여부
)