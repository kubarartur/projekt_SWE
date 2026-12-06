import numpy as np
import PyMPDATA as pmpd
import numba as nb


class ShallowWaterEquationsSolver():

    def __init__(self, *, h_initial: np.ndarray, options: pmpd.Options,
                 params: dict):
        grid_shape = h_initial.shape
        stepper = pmpd.Stepper(options=options, grid=grid_shape)

        kwargs = {
            'boundary_conditions': [pmpd.boundary_conditions.Periodic()] * 2,
            'halo': options.n_halo,
        }
        self.dt = params["dt"]
        self.cell_size = params["cell_size"]
        self.dt_over_dxy = [self.dt/d for d in self.cell_size]

        fluid_height = pmpd.ScalarField(h_initial, **kwargs)
        hu = [pmpd.ScalarField(np.zeros(grid_shape), **kwargs)]*2

        self.advector = pmpd.VectorField((
            np.zeros((grid_shape[0] + 1, grid_shape[1])),
            np.zeros((grid_shape[0], grid_shape[1] + 1))
        ), **kwargs)

        self.solvers = {
            "h": pmpd.Solver(stepper, fluid_height, self.advector),
            "hu": [pmpd.Solver(stepper, px, self.advector) for px in hu]}

    def __getitem__(self, key):
        return self.solvers[key].advectee.get()

    def _forwardEuler(self, *, axis, g_times_dt_over_dxy):
        for dim in range(2):
            advectee = self.solvers["hu"][dim].advectee.get()
            advectee[:] -= .5*g_times_dt_over_dxy*self['h'] *\
                np.gradient(self['h'], axis=dim)

    def _update_courant_numbers(self, *, axis, mask, dt_over_dxy):
        velocity = np.where(mask, np.nan, 0.)

        momentum = self.solvers["hu"][axis].advectee.get()

        np.divide(momentum, self['h'], where=mask, out=velocity)

        all = slice(None, None)
        all_but_last = slice(None, -1)
        all_but_first_and_last = slice(1, -1)

        velocity_at_cell_boundaries = velocity[(
            (all_but_last, all),
            (all, all_but_last),
        )[axis]] + np.diff(velocity, axis=axis) / 2
        courant_number = self.advector.get_component(axis)[(
            (all_but_first_and_last, all),
            (all, all_but_first_and_last)
        )[axis]]
        courant_number[:] = velocity_at_cell_boundaries * dt_over_dxy[axis]
        assert np.amax(np.abs(courant_number)) <= 1

    def advance(self, eps: float = 1e-7):
        mask = self['h'] > eps
        g = 9.81

        for dim in range(2):
            self._update_courant_numbers(axis=dim, mask=mask,
                                         dt_over_dxy=self.dt_over_dxy)

        self.solvers["h"].advance(n_steps=1)
        for dim in range(2):
            self._forwardEuler(axis=dim,
                               g_times_dt_over_dxy=g*self.dt_over_dxy[dim])
            self.solvers['hu'][dim].advance(n_steps=1)
            self._forwardEuler(axis=dim,
                               g_times_dt_over_dxy=g*self.dt_over_dxy[dim])

        return self.solvers["h"].advectee.get()
