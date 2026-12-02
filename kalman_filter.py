import numpy as np

class KalmanFilter1D:
    def __init__(self, process_noise=1e-4, measurement_noise=1e-2, initial_est_error=1.0):
        self.x = None
        self.P = np.eye(2) * initial_est_error
        self.Q = np.eye(2) * process_noise
        self.R = np.array([[measurement_noise]])
        self.H = np.array([[1.0, 0.0]])

    def update(self, measurement_dist, dt):
        if self.x is None:
            self.x = np.array([[measurement_dist], [0.0]])

        F = np.array([[1.0, dt], [0.0, 1.0]])

        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + self.Q

        z = np.array([[measurement_dist]])
        y = z - (self.H @ x_pred)

        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        self.x = x_pred + (K @ y)
        self.P = (np.eye(2) - (K @ self.H)) @ P_pred

        return float(self.x[0, 0])