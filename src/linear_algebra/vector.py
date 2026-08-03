from typing import Sequence
from exceptions.exceptions import DimensionMisMatchError, EmptyVectorError


class Vector:

    def _is_vector(self, vec: Sequence[float]):
        if not vec or len(vec) == 0:
            return False
        if not isinstance(vec, list):
            return False
        for item in vec:
            if not isinstance(item, (int, float)):
                return False
        return True

    def dot_product(self, a: Sequence[float], b: Sequence[float]) -> float:
        if not self._is_vector(a) or not self._is_vector(b):
            raise TypeError("Error: Arguments must be a list of integers")

        if len(a) != len(b):
            raise DimensionMisMatchError(
                "Error: Dimensions of the given vectors are not equal."
            )

        result = 0

        for i in range(len(a)):
            result += a[i] * b[i]
        return result

    def l_one_norm(self, v: Sequence[float]) -> float:
        if not self._is_vector(v):
            raise TypeError("Error: Argument must be a list of integers")

        if len(v) == 0 or not v:
            raise EmptyVectorError()

        result = 0

        for elem in v:
            result += abs(elem)
        return result

    def l_two_norm(self, v: Sequence[float]) -> float:
        if not self._is_vector(v):
            raise TypeError("Error: Argument must be a list of integers")

        if len(v) == 0 or not v:
            raise EmptyVectorError()

        result = 0

        for elem in v:
            result += elem * elem
        return result**0.5

    def cosine_similarity(self, a: Sequence[float], b: Sequence[float]) -> float:
        if not self._is_vector(a) or not self._is_vector(b):
            raise TypeError("Error: Arguments must be a list of integers")

        if len(a) != len(b):
            raise DimensionMisMatchError(
                "Error: Dimensions of the given vectors are not equal."
            )

        numerator = self.dot_product(a, b)
        denominator = self.l_two_norm(a) * self.l_two_norm(b)

        if denominator == 0:
            raise ZeroDivisionError()

        return round(numerator / denominator, 6)
