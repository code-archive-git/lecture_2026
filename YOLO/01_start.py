# python -m venv .env # 가상환경 생성
# .env 폴더 생성 확인
# .env/Scripts/activate.bat # 가상환경 실행
# 터미널 재실행
# 경로앞에 (.env) 가 붙어있으면 가상환경 실행 중
#  ctrl + shift + p 눌러서 python select interpreter 선택
# print('Hello, Python')

import torch
import torchvision
from ultralytics import YOLO
from pathlib import Path


# 이미지 주소
img_url = 'https://ultralytics.com/images/bus.jpg'
print(f'PyTourch 버전 : {torch.__version__}')
print(f'PyTorch vision 버전 : {torchvision.__version__}')
print(f'GPU 사용 여부 : {torch.cuda.is_available()}')

# 1. 사용할 모델을 지정
model = YOLO('yolo26n.pt') # 모델이 있으면 사용하고, 없으면 다운로드 받는다.

results = model.predict(
    img_url,    # 감지할 이미지
    save=True,  # 저장여부
    project='run/Myproject',    #저장할 경로
    name='result',  # 최종 폴더
    conf=0.5,   # 확률이 0.5 이상인 객체만 알려줌
    exist_ok=True   # 덮어쓰기 여부
)
# rus/detect/run/Myproject/result 폴더에 저장 된다.