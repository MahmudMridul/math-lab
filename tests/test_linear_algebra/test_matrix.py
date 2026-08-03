import pytest
from linear_algebra.matrix import Matrix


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
