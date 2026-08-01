class DimensionMisMatchError(Exception):
    def __init__(self):
        super().__init__("Error: Dimensions of the given vectors are not equal.")
