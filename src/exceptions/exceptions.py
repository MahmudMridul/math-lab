class DimensionMisMatchError(Exception):
    def __init__(self):
        super().__init__("Error: Dimensions of the given vectors are not equal.")


class EmptyVectorError(Exception):
    def __init__(self):
        super().__init__("Error: Given vector is empty")
