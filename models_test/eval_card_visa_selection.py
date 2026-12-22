"""P2：仅在 VisA 源域验证集选参并锁定，再用 VisA 权重测试 MVTec。"""
from paper_validation import main


if __name__ == '__main__':
    main((2,))
