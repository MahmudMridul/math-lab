from linear_algebra.vector import Vector
from linear_algebra.matrix import Matrix
from exceptions.exceptions import DimensionMisMatchError, EmptyVectorError


def main():
    try:
        vec = Vector()
        mat = Matrix()
        a = [1, 3, 5]
        b = [1, 5, 3]
        c = []
        m1 = [[1, 2, 3], [3, 4, 2]]
        m2 = [[1, 4, 2], [3, 4, 5], [3, 2, 1]]

        dot_product = vec.dot_product(a, b)
        print(dot_product)

        norm_l1 = vec.l_one_norm(a)
        norm_l2 = vec.l_two_norm(b)

        print(norm_l1, norm_l2)

        similarity = vec.cosine_similarity(a, b)
        print(similarity)

        mul = mat.multiply(m1, m2)

        print(mul)

    except (
        DimensionMisMatchError,
        EmptyVectorError,
        TypeError,
        ZeroDivisionError,
    ) as e:
        print(str(e))


if __name__ == "__main__":
    main()
