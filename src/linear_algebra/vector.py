from exceptions.exceptions import DimensionMisMatchError


class Vector:

    def dot_product(self, a: list[int], b: list[int]) -> int:
        if len(a) != len(b):
            raise DimensionMisMatchError()

        result = 0

        for i in range(len(a)):
            result += a[i] * b[i]
        return result
