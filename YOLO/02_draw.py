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
"""
print(f'이미지 경로 : {results[0].path}')
print(f'걸린시간 : {results[0].speed}')
print(f'원본데이터크기 : {results[0].orig_shape}')
print(f'클래스이름사전 : {results[0].names}')
print(f'탐지정보 : {results[0].boxes}')
"""
fig,ax = plt.subplots(figsize=(10,8))
ax.imshow(results[0].orig_img) # 원본버스사진

boxes = results[0].boxes

for box in boxes:
    # [[0.0, 230.4813995361328, 803.1958618164062, 750.6968383789062, 0.8806002140045166, 5.0]]
    #좌측 상단 꼭지점(x1,y1), 우측하단 꼭지점(x2,y2), 확신도, 분류번호
    x1,y1,x2,y2,conf,cls_id = box.data.tolist()[0]
    # [401.5979309082031, 490.589111328125, 803.1958618164062, 520.2154541015625]
    # 중심점(x,y),넓이,높이
    x,y,w,h = box.xywh.tolist()[0]

    cls_name = results[0].names[cls_id]    # cls_id 로 분류 이름 찾기
    colors = {0:'purple',5:'green'} # cls_id 에 따른 색상

    rect = patches.Rectangle(
        (x1,y1),w,h,    # 좌측 상단 지점,넓이,높리
        linewidth=3, # 선 두께
        edgecolor=colors[cls_id], # 선 색상
        facecolor='none' # 안쪽 채우기 없음
    )
    ax.add_patch(rect) # 생성한 그림 객체를 기존 이미지에 덧붙임

    # 무엇을 찾았는지 확신도는 얼마나 되는지 표시
    label_text = f'{cls_name}({conf:.2f})'
    ax.text(
        x1+7,y1-10, #글자의 좌측 모서리 좌표
        label_text, # 들어갈 텍스트
        color='white',  # 글자색상
        fontsize=12,    # 글자크기
        backgroundcolor=colors[cls_id], # 배경색
        
    )

plt.axis('off')
plt.show()
# 색상이 이상한 이유는 YOLO 에서 RGB 가 아닌 BGR 을 사용해서 이다.