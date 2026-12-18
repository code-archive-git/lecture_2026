from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolo26n.pt')
    results = model.train(
        data = 'dataset/data.yaml', # 학습 데이터 정보파일 위치
        epochs=10,   # 학습 횟수
        imgsz=[480,640],    #이미지크기
        batch=16,   # 한번에 처리할 이미지 수
        workers=2   # 사용할 스레드 수
    )
    print('학습종료')
    # 모델이 있다고 예측한 박스중 실제 정답비율
    print(f'정밀도(Precision) : {results.results_dict['metrics/precision(B)']:.4f}')
    # 실제 정답 객체중 모델이 찾아낸 비율 
    print(f'재현율(Recall) :  {results.results_dict['metrics/recall(B)']:.4f}')    