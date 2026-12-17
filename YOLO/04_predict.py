from ultralytics import YOLO
import matplotlib.pyplot as plt
from pathlib import Path

# 모델 불러오기
model = YOLO('runs/classify/train/weights/best.pt')

# test 에 있는 파일 아무거나 하나 지정
# 파일명을 명시하지 않으면 폴더 내 모든 파일을 예측시킨다.
test_img = 'fashion_mnist/test/Shirts/244.jpg'

# 예측 시키기
base_dir = Path(__file__).resolve().parent # 현재 파일이 있는 위치의 부모(YOLO)
target_path = (base_dir / "../").resolve() # 로 부터 상대경로 사용
print(target_path)

results = model.predict(
    source=test_img, # 예측할 이미지 경로
    save=True,  # 결과 저장 여부
    project=f'{target_path}/runs/classify/predict', # 저장 폴더 경로
    name='test_result', #최종 폴더
    exist_ok=True # 덮어쓰기 여부
)

# 분류 모델의 반환정보(탐지모델과는 다르다.)
idx = results[0].probs.top1
print(f'확률이 가장 높은 class idx : {idx}')
print(f'1 순위의 확신도 : {results[0].probs.top1conf}')
print(f'확률이 높은 5개 class : {results[0].probs.top5}')
print(f'1~5 순위의 확신도 : {results[0].probs.top5conf}')
print(f'클래스 이름들 : {results[0].names}')
print(f'원본데이터(numpy) : {results[0].orig_img.shape}')

plt.title(results[0].names[idx])
plt.imshow(results[0].orig_img)
plt.axis('off')
plt.show()