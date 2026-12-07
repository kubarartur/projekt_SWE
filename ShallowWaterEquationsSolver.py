import numpy as np
import PyMPDATA as pmpd
import numba.experimental as nbx
import collections.abc as col

import obstackle as obs

Float2D = np.ndarray[tuple[int, int], np.dtype[np.float64]]


@nbx.jitclass
class ShallowWaterEquationsSolver():

    def __init__(self, *,
                 h_initial: Float2D,
                 options: pmpd.Options,
                 params: dict,
                 u_initial: col.Iterable(Float2D),
                 obstackle: obs.Obstacle):

        grid_shape = h_initial.shape
        stepper = pmpd.Stepper(options=options, grid=grid_shape)

        kwargs = {
            'boundary_conditions': [pmpd.boundary_conditions.Periodic()
                                    for _ in range(2)],
            'halo': options.n_halo,
        }
        self.dt = params["dt"]
        self.cell_size = params["cell_size"]
        self.dt_over_dxy = [self.dt/d for d in self.cell_size]
        self.g = 9.81
        self.obstackle = obstackle
        self.H0 = params["H_0"]

        h_initial[self.obstackle.interior] = params["H_0"]

        fluid_height = pmpd.ScalarField(h_initial, **kwargs)
        hu = [pmpd.ScalarField(field*h_initial, **kwargs)
              for field in u_initial]

        self.advector = pmpd.VectorField((
            np.zeros((grid_shape[0] + 1, grid_shape[1])),
            np.zeros((grid_shape[0], grid_shape[1] + 1))
        ), **kwargs)

        self.solvers = {
            "h": pmpd.Solver(stepper, fluid_height, self.advector),
            "hu": [pmpd.Solver(stepper, px, self.advector) for px in hu]}

    def get_momentum(self, dim):
        return self.solvers["hu"][dim].advectee.get()

    @property
    def h(self):
        return self.solvers["h"].advectee.get()

    def _forwardEulerMomentum(self, *, momentum, force, dt):
        momentum += dt*force

    def _update_courant_numbers(self, *, axis, mask, dt_over_dxy):
        normal_dim = (["left", "right"], ["top", "bottom"])[axis]
        parallel_dim = (["top", "bottom"], ["top", "bottom"])[axis]
        corner_keys = ("bot_left", "top_left", "top_right", "bot_right")

        velocity = np.where(mask, np.nan, 0.)

        momentum = self.get_momentum(axis)
        np.divide(momentum, self.h, where=mask, out=velocity)
        for key in normal_dim:
            velocity[self.obstackle.boundary(key)] = 0
        for key in parallel_dim:
            velocity[self.obstackle.boundary(key)] =\
                velocity[self.obstackle.active_neighbours(key)]

        for key in corner_keys:
            np.mean(velocity[self.obstackle.active_neighbours(key)])

        all = slice(None, None)
        all_but_last = slice(None, -1)
        all_but_first_and_last = slice(1, -1)

        velocity_at_cell_boundaries = velocity[
            (
                (all_but_last, all),
                (all, all_but_last)
            )[axis]] + np.diff(velocity, axis=axis)/2

        box_boundary_velocity = np.mean(velocity[
            (
                ((0, -1), all),
                (all, (0, -1))
            )[axis]], axis=axis)

        courant_number_component = self.advector.get_component(axis)

        courant_number_component[
            (
                (all_but_first_and_last, all),
                (all, all_but_first_and_last)
            )[axis]] = velocity_at_cell_boundaries*dt_over_dxy[axis]

        first, last = (0, -1)
        for indx in (first, last):
            courant_number_component[
                (
                    (indx, all),
                    (all, indx)
                )[axis]] = box_boundary_velocity*dt_over_dxy[axis]

        assert np.amax(np.abs(courant_number_component)) <= 1

    def _assign_obstackle_ghost_h(self):

        self.h[self.obstackle.interior] = self.H0

        for key in ("left", "right", "top", "bottom"):
            self.h[self.obstackle.boundary(key)] =\
                self.h[self.obstackle.active_neighbours(key)]

        for key in ("top_left", "top_right", "bot_left", "bot_right"):
            self.h[self.obstackle.boundary(key)] =\
                np.mean(self.h[self.obstackle.active_neighbours(key)])

    def _get_rhs_component(self, dim):
        diff = (np.roll(self.h, -1, axis=dim) - np.roll(self.h, 1, axis=dim))

        return -0.5*self.g*self.h/self.cell_size[dim]*diff

    def advance(self, eps: float = 1e-7):
        mask = self.h > eps

        for dim in range(2):
            self._update_courant_numbers(axis=dim, mask=mask,
                                         dt_over_dxy=self.dt_over_dxy)
            self._assign_obstackle_ghost_h()

        self.solvers["h"].advance(n_steps=1)

        for dim in range(2):
            force = self._get_rhs_component(dim)
            self._forwardEulerMomentum(momentum=self.get_momentum(dim),
                                       force=force, dt=0.5*self.dt)
            self.solvers['hu'][dim].advance(n_steps=1)

            force = self._get_rhs_component(dim)
            self._forwardEulerMomentum(momentum=self.get_momentum(dim),
                                       force=force, dt=0.5*self.dt)
        return self.h
