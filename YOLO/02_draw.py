from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
# 경로(상대 경로/절대 경로)
# 상대 경로 : 현재 위치를 기준으로 (내부자가 아니면 알수 없기에 보안상 좋음) -> ./ 또는 생략
# ../ -> 지금으로 부터 한단계 위
# '../yolo26n.pt' -> 현재 파일이 위치한 곳에서 한단계 위 기준으로 yolo26n.pt 를 찾음
# 절대 경로 : 가장 꼭대기를 기준으로 (누구나 파악할 수 있음) -> /
# '/yolo26n.pt' -> 가장꼭대기(code-archive-git) 아래 yolo26n.pt 를 찾음


# 모델 불러오기
model = YOLO('../yolo26n.pt')

# 예측 시키기
# 상대 경로 활용
base_dir = Path(__file__).resolve().parent # 현재 파일이 있는 위치의 부모(YOLO)
target_path = (base_dir / "../bus.jpg").resolve() # 로 부터 상대경로 사용
print(target_path)

results = model.predict(
    target_path, # bus.jpg
    save=False,
    conf=0.5,
    exist_ok=True
)
# results 는 예측 결과가 들어있는 객체(여러장의 이미지를 예측할수도 있기에 리스트에 담아서 전달)
# print(results[0])
print(f'이미지 경로 : {results[0].path}')
print(f'걸린시간 : {results[0].speed}')
print(f'원본데이터크기 : {results[0].orig_shape}')
print(f'클래스이름사전 : {results[0].names}')
print(f'탐지정보 : {results[0].boxes}')

fig,ax = plt.subplots(figsize=(10,8))
ax.imshow(results[0].orig_img)

plt.axis('off')
plt.show()
# 색상이 이상한 이유는 YOLO 에서 RGB 가 아닌 BGR 을 사용해서 이다.