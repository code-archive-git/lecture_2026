from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 경로(상대 경로/절대 경로)
# 상대 경로 : 현재 위치를 기준으로 (내부자가 아니면 알수 없기에 보안상 좋음) -> ./ 또는 생략
# ../ -> 지금으로 부터 한단계 위
# '../yolo26n.pt' -> 현재 파일이 위치한 곳에서 한단계 위 기준으로 yolo26n.pt 를 찾음
# 절대 경로 : 가장 꼭대기를 기준으로 (누구나 파악할 수 있음) -> /
# '/yolo26n.pt' -> 가장꼭대기(code-archive-git) 아래 yolo26n.pt 를 찾음


# 모델 불러오기
model = YOLO('/yolo26n.pt')