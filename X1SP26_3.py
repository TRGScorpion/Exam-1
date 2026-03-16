"""This program attempts to solve a second-order ode of a circuit.
It only solves for I(t), not i1, i2 or Vc(t)."""

# region imports
from scipy.integrate import solve_ivp
import numpy as np
from matplotlib import pyplot as plt
import matplotlib.ticker as ticker
# endregion

# region class definitions
class circuit():
    def __init__(self, R=20, L=20, C=0.05, A=20, w=20, p=0):
        '''
        :param R: Resistance (Ohm)
        :param L: Inductance (Henry)
        :param C: Capacitance (Farad)
        :param A: Amplitude (V)
        :param w: Angular frequency rad/s)
        :param p: Phase angle (rad)
        '''
        # region attributes
        self.R = R
        self.L = L
        self.C = C
        self.A = A
        self.w = w
        self.p = p
        self.sol = None  # Store solve_ivp solution
        # endregion

    def ode_system(self, t, X):
        """
        ODE System:
        x[0] = Q (Charge)
        x[1] = I (Current) = dQ/dt
        """
        Q, I = X
        # Equation: L*dI/dt + R*I + Q/C = A*sin(w*t + p)
        # dI/dt = (A*sin(w*t + p) - R*I - Q/C) / L
        # Vc = L/(R*C)*i + L*dI/dt + R*i
        Qdot = I
        Idot = (self.A * np.sin(self.w * t + self.p) - self.R * I - Q / self.C) / self.L
        Vc = 2*self.L/(self.R*self.C)*I + self.L*Idot + self.R*I #did not work
        return [Qdot, Idot]


    def simulate(self, t=10, pts=500):
        """For simulating transient behavior of circuit.
        :param self: Values of the circuit
        :param t: Time (s)
        :param pts: Number of points to simulate"""
        tSpan = (0, t)
        tEval = np.linspace(0, t, pts)

        # Initial conditions: Charge=0, Current=0
        X0 = [0, 0]

        # Solve ODE
        self.sol = solve_ivp(self.ode_system, tSpan, X0, t_eval=tEval, method='RK45') #stores the value of the solution

    def doPlot(self, ax=None):
        """Plots the simulation of the circuit
        param self: Values of the circuit
        param ax: Matplotlib axes object"""
        if self.sol is None:
            print("Run simulate() first")
            return

        if ax == None:
            fig, ax = plt.subplots()
            QTPlotting = False
        else:
            QTPlotting = True

        # Plotting
        ax.plot(self.sol.t, self.sol.y[1], label='I(t)')
        ax.set_xlabel('t (s)')
        ax.set_ylabel('I (A)')
        ax = plt.gca()  # gets the axes for modification
        ax.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.1f}'))  # converts the int on the x-axis to floats, and have it be one decimal
        ax.tick_params(axis='both', direction='in', which='major', right=True,top=True)  # puts the major axis tick marks on all sides, and has them facing inward
        ax.grid(True)
        ax.legend()


        if not QTPlotting:
            #Adjusting the view of the graph
            plt.xlim(0, 10)
            #View graph
            plt.show()


# endregion

# region function definitions
def main():
    """For solving problem 2 on exam."""
    while True:
        # Create circuit object
        R = float(input("Enter Resistance R (Ohms): "))
        L = float(input("Enter Inductance L (H): "))
        C = float(input("Enter Capacitance C (F): "))
        A = float(input("Enter Amplitude A (V): "))
        W = float(input("Enter Frequency ω (rad/s): "))
        P = float(input("Enter Phase φ (rad): "))
        Circuit = circuit(R, L, C, A, W, P)

        # Run simulation
        print("Simulating RLC circuit...")
        Circuit.simulate(t=10, pts=500)

        # Plot results
        print("Plotting results...")
        Circuit.doPlot()



        cont = input("Simulate again with new values? (y/n): ").lower()
        if cont != 'y':
            break

# endregion

# region function calls
if __name__ == "__main__":
    main()
# endregion