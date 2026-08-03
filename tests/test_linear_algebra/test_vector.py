import pytest
from linear_algebra.vector import Vector
from exceptions.exceptions import DimensionMisMatchError


@pytest.fixture
def vector():
    return Vector()


class TestIsVector:
    def test_valid_int_list(self, vector):
        assert vector._is_vector([1, 2, 3]) is True

    def test_valid_float_list(self, vector):
        assert vector._is_vector([1.0, 2.5, 3.3]) is True

    def test_valid_mixed_list(self, vector):
        assert vector._is_vector([1, 2.5, 3]) is True

    def test_valid_negative_numbers(self, vector):
        assert vector._is_vector([-1, -2.5, 3]) is True

    def test_empty_list_is_invalid(self, vector):
        assert vector._is_vector([]) is False

    def test_rejects_tuple(self, vector):
        assert vector._is_vector((1, 2, 3)) is False

    def test_rejects_set(self, vector):
        assert vector._is_vector({1, 2, 3}) is False

    def test_rejects_string(self, vector):
        assert vector._is_vector("123") is False

    def test_rejects_none(self, vector):
        assert vector._is_vector(None) is False

    def test_rejects_non_numeric_item(self, vector):
        assert vector._is_vector([1, "2", 3]) is False

    def test_rejects_none_item(self, vector):
        assert vector._is_vector([1, None, 3]) is False

    def test_rejects_nested_list_item(self, vector):
        assert vector._is_vector([1, [2], 3]) is False


class TestDotProduct:
    def test_basic_ints(self, vector):
        assert vector.dot_product([1, 2, 3], [4, 5, 6]) == 32

    def test_basic_floats(self, vector):
        assert vector.dot_product([1.5, 2.0], [2.0, 3.0]) == 9.0

    def test_mixed_int_float(self, vector):
        assert vector.dot_product([1, 2.5], [2, 2]) == 7.0

    def test_negative_numbers(self, vector):
        assert vector.dot_product([-1, 2], [3, -4]) == -11

    def test_orthogonal_vectors_result_zero(self, vector):
        assert vector.dot_product([1, 0], [0, 1]) == 0

    def test_empty_vectors_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.dot_product([], [])

    def test_single_element(self, vector):
        assert vector.dot_product([3], [4]) == 12

    def test_dimension_mismatch_raises(self, vector):
        with pytest.raises(DimensionMisMatchError):
            vector.dot_product([1, 2], [1, 2, 3])

    def test_non_list_first_arg_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.dot_product((1, 2), [1, 2])

    def test_non_list_second_arg_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.dot_product([1, 2], (1, 2))

    def test_invalid_item_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.dot_product([1, "x"], [1, 2])


class TestLOneNorm:
    def test_basic_positive(self, vector):
        assert vector.l_one_norm([1, 2, 3]) == 6

    def test_negative_numbers_take_absolute_value(self, vector):
        assert vector.l_one_norm([-1, 2, -3]) == 6

    def test_floats(self, vector):
        assert vector.l_one_norm([1.5, -2.5]) == 4.0

    def test_single_element(self, vector):
        assert vector.l_one_norm([-5]) == 5

    def test_zero_vector(self, vector):
        assert vector.l_one_norm([0, 0, 0]) == 0

    def test_empty_list_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.l_one_norm([])

    def test_non_list_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.l_one_norm((1, 2, 3))

    def test_invalid_item_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.l_one_norm([1, "x"])


class TestLTwoNorm:
    def test_basic_3_4_5_triangle(self, vector):
        assert vector.l_two_norm([3, 4]) == 5.0

    def test_negative_numbers(self, vector):
        assert vector.l_two_norm([-3, -4]) == 5.0

    def test_single_element(self, vector):
        assert vector.l_two_norm([5]) == 5.0

    def test_zero_vector(self, vector):
        assert vector.l_two_norm([0, 0, 0]) == 0.0

    def test_floats(self, vector):
        assert vector.l_two_norm([1.5, 2.0]) == pytest.approx(2.5)

    def test_empty_list_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.l_two_norm([])

    def test_non_list_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.l_two_norm((1, 2))

    def test_invalid_item_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.l_two_norm([1, "x"])


class TestCosineSimilarity:
    def test_identical_vectors(self, vector):
        assert vector.cosine_similarity([1, 2], [1, 2]) == 1.0

    def test_identical_non_unit_vectors(self, vector):
        assert vector.cosine_similarity([3, 4], [3, 4]) == 1.0

    def test_orthogonal_vectors(self, vector):
        assert vector.cosine_similarity([1, 0], [0, 1]) == 0.0

    def test_opposite_vectors(self, vector):
        assert vector.cosine_similarity([1, 0], [-1, 0]) == -1.0

    def test_known_angle_result(self, vector):
        # a=[1,0], b=[1,1] -> cos(45 deg) = 0.707107
        assert vector.cosine_similarity([1, 0], [1, 1]) == pytest.approx(0.707107)

    def test_dimension_mismatch_raises(self, vector):
        with pytest.raises(DimensionMisMatchError):
            vector.cosine_similarity([1, 2], [1, 2, 3])

    def test_non_list_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.cosine_similarity((1, 2), [1, 2])

    def test_invalid_item_raises_type_error(self, vector):
        with pytest.raises(TypeError):
            vector.cosine_similarity([1, "x"], [1, 2])

    def test_first_vector_zero_raises_zero_division(self, vector):
        with pytest.raises(ZeroDivisionError):
            vector.cosine_similarity([0, 0], [1, 2])

    def test_second_vector_zero_raises_zero_division(self, vector):
        with pytest.raises(ZeroDivisionError):
            vector.cosine_similarity([1, 2], [0, 0])

    def test_both_vectors_zero_raises_zero_division(self, vector):
        with pytest.raises(ZeroDivisionError):
            vector.cosine_similarity([0, 0], [0, 0])
