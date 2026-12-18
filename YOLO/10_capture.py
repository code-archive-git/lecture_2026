import cv2
import os

cap = cv2.VideoCapture('C:/img/mic.mp4')

frame_cnt = 0   # n프레임 마다 캡쳐하기 위한 기준
cap_cnt = 0     # 파일저장시 넘버링

if not os.path.isdir('dataset/source'):
    os.makedirs('dataset/source')
    print('폴더 생성')

while True:
    success,frame = cap.read() # 프레임 읽어오기

    if not success:
        print('더이상 읽을 프레임이 없습니다.')
        break

    resize_frame = cv2.resize(frame,(480,640)) # 사이즈 줄요주기
    cv2.imshow('capture',resize_frame)    # 보여주기

    # 특정 프레임마다 캡쳐 -> 저장
    if frame_cnt%30 == 0:
        file_name = f'dataset/source/{cap_cnt}.jpg'
        cv2.imwrite(file_name,resize_frame)
        print(f'{file_name} 저장 됨')
        cap_cnt += 1

    frame_cnt += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()