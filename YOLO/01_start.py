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