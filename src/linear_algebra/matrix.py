from typing import Sequence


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
