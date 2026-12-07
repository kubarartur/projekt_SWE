import numpy as np


class Obstackle():

    def __init__(self):
        pass

    @property
    def interior(self):
        return None

    @property
    def boundary(self):
        return None


class Rectangle():

    def __init__(self, *,
                 bottom_left: list,
                 top_right: list):

        x0, y0 = bottom_left
        x1, y1 = top_right
        self.corners = np.array([
            [x0, y0],
            [x0, y1],
            [x1, y1],
            [x1, y0]
        ])

        wallsx = []
        wallsy = []

        this_indices = np.array([0, 1, 2, 3], dtype=np.uint8)
        next_indices = np.array([1, 2, 3, 0], dtype=np.uint8)
        X = 0
        Y = 1
        for this, new in zip(self.corners[this_indices],
                             self.corners[next_indices]):
            num = max(
                abs(this[X] - new[X]),
                abs(this[Y] - new[Y])
            ) + 1

            wallx = np.linspace(this[X], new[X], num, dtype=np.uint8)
            wally = np.linspace(this[Y], new[Y], num, dtype=np.uint8)

            wallsx.append(wallx)
            wallsy.append(wally)

        self.wall_rows = np.concatenate(wallsx, 0)
        self.wall_cols = np.concatenate(wallsy, 0)

    @property
    def boundary(self):
        return (self.wall_rows, self.wall_cols)

    @property
    def interior(self):
        X = 0
        Y = 1
        return (slice(self.corners[0][X], self.corners[2][X]),
                slice(self.corners[0][Y], self.corners[2][Y]))
