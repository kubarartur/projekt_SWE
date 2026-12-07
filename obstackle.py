import numpy as np
import abc


class Obstacle(abc.ABC):

    def __init__(self):
        self.wall_keys = ("left", "right", "top", "bottom")
        self.corner_keyus = ("bot_left", "top_left", "top_right", "bot_right")

        self.boundary_rows = dict({})
        self.boundary_cols = dict({})
        self.neigh_rows = dict({})
        self.neigh_cols = dict({})
        pass

    @abc.abstractmethod
    def boundary(self, key):
        return (None, None)

    @abc.abstractmethod
    def active_neighbours(self, key):
        return (None, None)

    @property
    @abc.abstractmethod
    def interior(self):
        return None

    @property
    @abc.abstractmethod
    def n_corners(self):
        return None

    @property
    @abc.abstractmethod
    def n_walls(self):
        return None


class Rectangle(Obstacle):

    def __init__(self, *,
                 bottom_left: list,
                 top_right: list):

        super().__init__()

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
        left, right, up, down = ((-1, 0), (1, 0), (0, 1), (0, -1))
        this_corner_indices = np.array([0, 1, 2, 3], dtype=np.int32)
        next_corner_indices = np.array([1, 2, 3, 0], dtype=np.int32)

        wall_neigh_dirs = (left, up, right, down)
        wall_types = ("left", "top", "right", "bottom")
        but_corners = slice(1, -1)

        X = 0
        Y = 1
        for this, new, direction, wall_type\
                in zip(self._corners[this_corner_indices],
                       self._corners[next_corner_indices],
                       wall_neigh_dirs,
                       wall_types):

            axis = np.argmax(
                (abs(this[X] - new[X]),
                 abs(this[Y] - new[Y]))
            )

            num = ((abs(this[X] - new[X]),
                    abs(this[Y] - new[Y]))
                   )[axis] + 1

            self.boundary_rows[wall_type] =\
                np.linspace(this[X], new[X], num, dtype=np.int32)[but_corners]
            self.boundary_cols[wall_type] =\
                np.linspace(this[Y], new[Y], num, dtype=np.int32)[but_corners]

            self.neigh_rows[wall_type] =\
                self.boundary_rows[wall_type].astype(np.int32) + direction[X]

            self.neigh_cols[wall_type] =\
                self.boundary_cols[wall_type].astype(np.int32) + direction[Y]

    def __make_corners_and_corner_neighbours(self):
        X = 0
        Y = 1

        corner_types = [
            "bot_left",
            "top_left",
            "top_right",
            "bot_right"
        ]

        neigh_increments = [
            np.array(((-1, 0), (0, -1))),
            np.array(((-1, 0), (0, 1))),
            np.array(((1, 0), (0, 1))),
            np.array(((1, 0), (0, -1)))
        ]
        for corner, corner_type, increment\
                in zip(self._corners, corner_types, neigh_increments):

            self.boundary_rows[corner_type] = np.array(corner[X])

            self.boundary_cols[corner_type] = np.array(corner[Y])

            self.neigh_rows[corner_type] = np.array([
                np.array(corner[X]) + increment[0][X],
                np.array(corner[X]) + increment[1][X]
            ])

            self.neigh_cols[corner_type] = np.array([
                np.array(corner[Y]) + increment[0][Y],
                np.array(corner[Y]) + increment[1][Y]
            ])

    def boundary(self, key):
        return (self.boundary_rows[key], self.boundary_cols[key])

    def active_neighbours(self, key):
        return (self.neigh_rows[key], self.neigh_cols[key])

    @property
    def interior(self):
        X = 0
        Y = 1
        return (slice(self._corners[0][X], self._corners[2][X] + 1),
                slice(self._corners[0][Y], self._corners[2][Y] + 1))

    @property
    def n_corners(self):
        return 4

    @property
    def n_walls(self):
        return 4


class Failhere(Obstacle):
    def __init__(self):
        pass

