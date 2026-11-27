# 유용한 사용처:
# - 함수 실행시간 측정
# - 로그 기록
# - 사용자 권한 검사
# - 예외 처리
# - 함수 호출 횟수 기록

import time

def timer(func):
    def wrapper():
        start = time.perf_counter()
        func()
        elapsed = time.perf_counter() - start
        print("소요시간: ", round(elapsed,6),"초")
    return wrapper

@timer
def hello():
    print("안녕하세요")
    time.sleep(1)
    print("반갑습니다.")

hello()

@timer
def study():
    print("NPU 공부 중입니다")
    time.sleep(1.5)

study()