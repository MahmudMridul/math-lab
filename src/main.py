from linear_algebra.vector import Vector
from exceptions.exceptions import DimensionMisMatchError


def main():
    try:
        vec = Vector()
        a = [1, 3, 5]
        b = [1, 5, 3, 6, 2]

        dot_product = vec.dot_product(a, b)
        print(dot_product)

    except DimensionMisMatchError as e:
        print(str(e))


if __name__ == "__main__":
    main()
