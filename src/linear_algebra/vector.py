from exceptions.exceptions import DimensionMisMatchError, EmptyVectorError


class Vector:

    def _is_vector(self, vec: list[int]):
        if not isinstance(vec, list):
            return False
        for item in vec:
            if not isinstance(item, int):
                return False
        return True

    def dot_product(self, a: list[int], b: list[int]) -> int:
        if not self._is_vector(a) or not self._is_vector(b):
            raise TypeError("Error: Arguments must be a list of integers")

        if len(a) != len(b):
            raise DimensionMisMatchError()

        result = 0

        for i in range(len(a)):
            result += a[i] * b[i]
        return result

    def l_one_norm(self, v: list[int]) -> int:
        if not self._is_vector(v):
            raise TypeError("Error: Argument must be a list of integers")

        if len(v) == 0 or not v:
            raise EmptyVectorError

        result = 0

        for elem in v:
            result += abs(elem)
        return result

    def l_two_norm(self, v: list[int]) -> int:
        if not self._is_vector(v):
            raise TypeError("Error: Argument must be a list of integers")

        if len(v) == 0 or not v:
            raise EmptyVectorError

        result = 0

        for elem in v:
            result += elem * elem
        return result
