from math import sqrt

def distance(a, b):
    # 两个向量必须同维，避免 zip 静默截断较长的向量。
    if len(a) != len(b):
        raise ValueError("a and b must have the same dimension")

    # 对各维度的坐标差求平方，累加后开平方。
    return sqrt(sum((y - x) ** 2 for x, y in zip(a, b)))