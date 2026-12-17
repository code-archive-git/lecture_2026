import os
from torchvision import datasets
from tqdm import tqdm
from ultralytics import YOLO

class_name = ["T-shirts","Trouser","Pullover","Dress","Coar",
              "Sandal","Shirts","Sneaker","Bag","Ankle-boot"]

# 1. YOLO 는 이미지 기반으로 예측하므로 fashion-mnist 이미지를 받아야 한다.
def download_image(split='train'):
    # train 또는 test 이미질르 다운로드 받는다.
    # split == 'train' 일 경우 True, 아니면 False 를 is_train 에 담는다.
    is_train = True if split == 'train' else False

    dataset = datasets.FashionMNIST(root='./data', train=is_train, download=True)
    # print(dataset)

    # 가지고 있는 데이터셋의 이미지 갯수 만큼 돌면서
    for idx in tqdm(range(len(dataset))):
        img,label = dataset[idx] # 이미지, 라벨 추출
        label_name = class_name[label] # 라벨로써 이름을 만든다.
        #fashion_mnist/train/Sandal/0.jpg 형태로 저장
        save_dir = os.path.join('fashion_mnist',split,label_name) # 저장 폴더 경로 생성
        os.makedirs(save_dir,exist_ok=True) # 실제로 디렉토리(폴더) 생성
        img.save(os.path.join(save_dir,f'{idx}.jpg')) # 파일 저장

# download_image('train')
# download_image('test')

if __name__ == '__main__': # 멀티스레드환경(여러명이 동시다발적으로 일하는 환경) 에서 main 만 사용하도록 지정
    model = YOLO('yolo26n-cls.pt') # 분류 특화 모델

    model.train(
        data = 'fashion_mnist', # 학습할 데이터 최상위 폴더 경로 지정
        exist_ok=True, # 학습할때 마다 result 폴더 생성, 이거 겹쳐쓰기 가능 여부
        epochs=5, # 학습 횟수
        imgsz = 28, # 학습하는 이미지 크기(28*28)
        batch=64, # 한번에 처리할 미니배치 크기
        workers=1, # 데이터 로딩에 사용할 CPU 수(조수를 몇명 둘래?)
    )
    print('모델 학습 완료')
    # runs/classify/train/weights/best.pt
    # last.pt <- 최종 epoch 의 모델
    # best.pt <- 가장 높은 정확도를 기록한 모델
    # confusion_matrix <- 예측과 실제가 얼마나 정확한지, 어디에서 많이 오해가 생기는지 확인