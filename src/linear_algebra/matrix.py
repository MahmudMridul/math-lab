from typing import Sequence
from exceptions.exceptions import DimensionMisMatchError


class Matrix:

    def _is_matrix(self, mat: Sequence[Sequence[float]]) -> bool:
        if not mat or len(mat) == 0:
            return False

        row_len = len(mat[0])

        if not isinstance(mat, list):
            return False
        for vec in mat:
            if len(vec) != row_len:
                return False
            if not self._is_vector(vec):
                return False
        return True

    def _is_vector(self, vec: Sequence[float]):
        if not vec or len(vec) == 0:
            return False
        if not isinstance(vec, list):
            return False
        for item in vec:
            if not isinstance(item, (int, float)):
                return False
        return True

    def add(
        self, mat_one: Sequence[Sequence[float]], mat_two: Sequence[Sequence[float]]
    ) -> Sequence[Sequence[float]]:
        if not self._is_matrix(mat_one) or not self._is_matrix(mat_two):
            raise TypeError("Error: both arguments must be matrix")

        dimension_matches = len(mat_one) == len(mat_two) and len(mat_one[0]) == len(
            mat_two[0]
        )
        if not dimension_matches:
            raise DimensionMisMatchError("Error: matrices must have same dimension")

        result = []

        for row in range(len(mat_one)):
            result.append([])
            for col in range(len(mat_one[0])):
                result[row].append(mat_one[row][col] + mat_two[row][col])

        return result
