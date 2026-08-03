class DimensionMisMatchError(Exception):
    def __init__(self, msg: str = ""):
        super().__init__()


class EmptyVectorError(Exception):
    def __init__(self):
        super().__init__("Error: Given vector is empty")
