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

    @property
    def n_corners(self):
        return None

    @property
    def n_walls(self):
        return None


class Rectangle():

    def __init__(self, *,
                 bottom_left: list,
                 top_right: list):

        x0, y0 = bottom_left
        x1, y1 = top_right
        self._corners = np.array([
            [x0, y0],
            [x0, y1],
            [x1, y1],
            [x1, y0]
        ])

        self.__make_walls_and_wall_neighbours()
        self.__make_corners_and_corner_neighbours()

    def __make_walls_and_wall_neighbours(self):
        wallsx = []
        wallsy = []
        wall_neighsx = []
        wall_neighsy = []

        left, right, up, down = ((-1, 0), (1, 0), (0, 1), (0, -1))
        this_corner_indices = np.array([0, 1, 2, 3], dtype=np.uint8)
        next_corner_indices = np.array([1, 2, 3, 0], dtype=np.uint8)

        wall_neigh_dirs = (left, up, right, down)
        but_corners = slice(1, -1)

        X = 0
        Y = 1
        for this, new, direction in zip(self._corners[this_corner_indices],
                                        self._corners[next_corner_indices],
                                        wall_neigh_dirs):

            axis = np.argmax(
                (abs(this[X] - new[X]),
                 abs(this[Y] - new[Y]))
            )

            num = ((abs(this[X] - new[X]),
                    abs(this[Y] - new[Y]))
                   )[axis] + 1

            wallx =\
                np.linspace(this[X], new[X], num, dtype=np.uint8)[but_corners]
            wally =\
                np.linspace(this[Y], new[Y], num, dtype=np.uint8)[but_corners]

            wall_neighx = wallx.astype(np.int32) + direction[X]
            wall_neighy = wally.astype(np.int32) + direction[Y]

            wallsx.append(wallx)
            wallsy.append(wally)
            wall_neighsx.append(wall_neighx)
            wall_neighsy.append(wall_neighy)

        self.wall_rows = np.concatenate(wallsx, 0)
        self.wall_cols = np.concatenate(wallsy, 0)

        self.wall_neigh_rows = np.concatenate(wall_neighsx, 0)
        self.wall_neigh_cols = np.concatenate(wall_neighsy, 0)

    def __make_corners_and_corner_neighbours(self):
        X = 0
        Y = 1
        self.corner_rows = np.array([corner[X] for corner in self._corners])
        self.corner_cols = np.array([corner[Y] for corner in self._corners])

        xincrements = np.array([-1, -1, 1, 1])
        yincrements = np.array([-1, 1, 1, -1])
        self.corner_neigh_rows = np.concatenate([
            self.corner_rows,
            self.corner_rows + xincrements
        ])
        self.corner_neigh_cols = np.concatenate([
            self.corner_cols + yincrements,
            self.corner_cols
        ])

    @property
    def walls(self):
        return (self.wall_rows, self.wall_cols)

    @property
    def corners(self):
        return (self.corner_rows, self.corner_cols)

    @property
    def interior(self):
        X = 0
        Y = 1
        return (slice(self._corners[0][X], self._corners[2][X] + 1),
                slice(self._corners[0][Y], self._corners[2][Y] + 1))

    @property
    def wall_active_neigh(self):
        return (self.wall_neigh_rows, self.wall_neigh_cols)

    @property
    def corner_active_neigh(self):
        return (self.corner_neigh_rows, self.corner_neigh_cols)

    @property
    def n_corners(self):
        return 4

    @property
    def n_walls(self):
        return 4
