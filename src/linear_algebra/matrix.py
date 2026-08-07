from typing import Sequence, MutableSequence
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

    def multiply(
        self, mat_one: Sequence[Sequence[float]], mat_two: Sequence[Sequence[float]]
    ) -> list[list[float]]:
        if not self._is_matrix(mat_one) or not self._is_matrix(mat_two):
            raise TypeError("Error: both arguments must be matrix")

        dimension_ok = len(mat_one[0]) == len(mat_two)

        if not dimension_ok:
            raise DimensionMisMatchError(
                "Error: the number of columns in the first matrix must be equal to the number of rows in the second matrix"
            )

        result = self._create_zero_matrix(len(mat_one), len(mat_two[0]))

        for row in range(len(result)):
            for col in range(len(result[0])):
                for i in range(len(mat_two)):
                    result[row][col] += mat_one[row][i] * mat_two[i][col]

        return result

    def transpose(self, mat: Sequence[Sequence[float]]) -> list[list[float]]:
        if not self._is_matrix(mat):
            raise TypeError("Error: both arguments must be matrix")

        rows, cols = len(mat), len(mat[0])
        result = self._create_zero_matrix(cols, rows)

        for row in range(cols):
            for col in range(rows):
                result[row][col] = mat[col][row]
        return result

    def _create_zero_matrix(self, row: int, col: int) -> list[list[float]]:
        matrix = [[0.] * col for _ in range(row)]
        return matrix 
