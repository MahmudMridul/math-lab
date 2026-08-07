import pytest
from linear_algebra.matrix import Matrix
from exceptions.exceptions import DimensionMisMatchError


@pytest.fixture
def matrix():
    return Matrix()


class TestIsMatrix:
    def test_valid_int_matrix(self, matrix):
        assert matrix._is_matrix([[1, 2], [3, 4]]) is True

    def test_valid_float_matrix(self, matrix):
        assert matrix._is_matrix([[1.0, 2.5], [3.3, 4.1]]) is True

    def test_valid_mixed_matrix(self, matrix):
        assert matrix._is_matrix([[1, 2.5], [3, 4]]) is True

    def test_valid_negative_numbers(self, matrix):
        assert matrix._is_matrix([[-1, -2.5], [3, -4]]) is True

    def test_matrix_with_empty_rows_is_invalid(self, matrix):
        assert matrix._is_matrix([[], []]) is False

    def test_single_row_matrix(self, matrix):
        assert matrix._is_matrix([[1, 2, 3]]) is True

    def test_empty_matrix_is_invalid(self, matrix):
        assert matrix._is_matrix([]) is False

    def test_rejects_non_list_truthy_sequence(self, matrix):
        class FakeSequence:
            def __len__(self):
                return 2

            def __getitem__(self, index):
                return [1, 2]

            def __bool__(self):
                return True

            def __iter__(self):
                yield [1, 2]
                yield [3, 4]

        assert matrix._is_matrix(FakeSequence()) is False

    def test_rejects_tuple_raises_type_error(self, matrix):
        with pytest.raises(TypeError):
            matrix._is_matrix((1, 2, 3))

    def test_rejects_set_raises_type_error(self, matrix):
        with pytest.raises(TypeError):
            matrix._is_matrix({1, 2, 3})

    def test_rejects_none(self, matrix):
        assert matrix._is_matrix(None) is False

    def test_rejects_string(self, matrix):
        assert matrix._is_matrix("123") is False

    def test_rejects_row_as_tuple(self, matrix):
        assert matrix._is_matrix([(1, 2), (3, 4)]) is False

    def test_rejects_row_as_non_list_raises_type_error(self, matrix):
        with pytest.raises(TypeError):
            matrix._is_matrix([1, 2, 3])

    def test_rejects_unequal_row_lengths(self, matrix):
        assert matrix._is_matrix([[1, 2], [3, 4, 5]]) is False

    def test_rejects_non_numeric_item(self, matrix):
        assert matrix._is_matrix([[1, "2"], [3, 4]]) is False

    def test_rejects_none_item(self, matrix):
        assert matrix._is_matrix([[1, None], [3, 4]]) is False

    def test_rejects_nested_list_item(self, matrix):
        assert matrix._is_matrix([[1, [2]], [3, 4]]) is False


class TestAdd:
    def test_add_valid_matrices(self, matrix):
        assert matrix.add([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [[6, 8], [10, 12]]

    def test_add_float_matrices(self, matrix):
        assert matrix.add([[1.5, 2.5]], [[1.5, 2.5]]) == [[3.0, 5.0]]

    def test_add_single_element_matrices(self, matrix):
        assert matrix.add([[1]], [[2]]) == [[3]]

    def test_add_raises_type_error_when_first_arg_not_matrix(self, matrix):
        with pytest.raises(TypeError):
            matrix.add(None, [[1, 2], [3, 4]])

    def test_add_raises_type_error_when_second_arg_not_matrix(self, matrix):
        with pytest.raises(TypeError):
            matrix.add([[1, 2], [3, 4]], None)

    def test_add_raises_type_error_when_both_args_not_matrix(self, matrix):
        with pytest.raises(TypeError):
            matrix.add(None, None)

    def test_add_raises_dimension_mismatch_for_different_row_count(self, matrix):
        with pytest.raises(DimensionMisMatchError):
            matrix.add([[1, 2]], [[1, 2], [3, 4]])

    def test_add_raises_dimension_mismatch_for_different_column_count(self, matrix):
        with pytest.raises(DimensionMisMatchError):
            matrix.add([[1, 2, 3]], [[1, 2]])


class TestMultiply:
    def test_multiply_square_matrices(self, matrix):
        assert matrix.multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]) == [
            [19.0, 22.0],
            [43.0, 50.0],
        ]

    def test_multiply_rectangular_matrices(self, matrix):
        assert matrix.multiply([[1, 2, 3]], [[1], [2], [3]]) == [[14.0]]

    def test_multiply_single_element_matrices(self, matrix):
        assert matrix.multiply([[2]], [[3]]) == [[6.0]]

    def test_multiply_float_matrices(self, matrix):
        assert matrix.multiply([[1.5, 2.0]], [[1.0], [2.0]]) == [[5.5]]

    def test_multiply_produces_non_square_result(self, matrix):
        assert matrix.multiply([[1, 2], [3, 4], [5, 6]], [[1, 0], [0, 1]]) == [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]

    def test_multiply_raises_type_error_when_first_arg_not_matrix(self, matrix):
        with pytest.raises(TypeError):
            matrix.multiply(None, [[1, 2], [3, 4]])

    def test_multiply_raises_type_error_when_second_arg_not_matrix(self, matrix):
        with pytest.raises(TypeError):
            matrix.multiply([[1, 2], [3, 4]], None)

    def test_multiply_raises_type_error_when_both_args_not_matrix(self, matrix):
        with pytest.raises(TypeError):
            matrix.multiply(None, None)

    def test_multiply_raises_dimension_mismatch_when_incompatible(self, matrix):
        with pytest.raises(DimensionMisMatchError):
            matrix.multiply([[1, 2], [3, 4]], [[1, 2], [3, 4], [5, 6]])


class TestTranspose:
    def test_transpose_square_matrix(self, matrix):
        assert matrix.transpose([[1, 2], [3, 4]]) == [[1.0, 3.0], [2.0, 4.0]]

    def test_transpose_rectangular_matrix(self, matrix):
        assert matrix.transpose([[1, 2, 3], [4, 5, 6]]) == [
            [1.0, 4.0],
            [2.0, 5.0],
            [3.0, 6.0],
        ]

    def test_transpose_single_row_matrix(self, matrix):
        assert matrix.transpose([[1, 2, 3]]) == [[1.0], [2.0], [3.0]]

    def test_transpose_single_column_matrix(self, matrix):
        assert matrix.transpose([[1], [2], [3]]) == [[1.0, 2.0, 3.0]]

    def test_transpose_single_element_matrix(self, matrix):
        assert matrix.transpose([[5]]) == [[5.0]]

    def test_transpose_float_matrix(self, matrix):
        assert matrix.transpose([[1.5, 2.5]]) == [[1.5], [2.5]]

    def test_transpose_raises_type_error_when_arg_not_matrix(self, matrix):
        with pytest.raises(TypeError):
            matrix.transpose(None)
