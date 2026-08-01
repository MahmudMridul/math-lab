from linear_algebra.vector import Vector
from exceptions.exceptions import DimensionMisMatchError, EmptyVectorError


def main():
    try:
        vec = Vector()
        a = [1, 3, 5]
        b = [1, 5, 3]
        c = []

        dot_product = vec.dot_product(a, b)
        print(dot_product)

        norm_l1 = vec.l_one_norm(a)
        norm_l2 = vec.l_two_norm(b)

        print(norm_l1, norm_l2)

        similarity = vec.cosine_similarity(a, b)
        print(similarity)

    except (
        DimensionMisMatchError,
        EmptyVectorError,
        TypeError,
        ZeroDivisionError,
    ) as e:
        print(str(e))


if __name__ == "__main__":
    main()
