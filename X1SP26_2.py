"""This program solves an ode using solve.ivp and quad. It compares these two methods via graphing."""

# region imports
#here you must import all the necessary functions/modules etc. to solve the problem
import numpy as np
from scipy.integrate import quad, solve_ivp
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
# endregion

# region function definitions
def S(x):
    func = lambda t: np.sin(t**2) #creates the function to integrate
    s = quad(func, 0, x)  # the solution for S(x) found using quad
    return s[0]

def Exact(x):
    y = 1/np.abs(2.5-S(x))+0.01*x**2
    return y  # exact solution for i.v.p. at x

def ODE_System(x, y):
    Y =  y[0]  # rename first state variable into convenient name
    Ydot = (Y - 0.01*x**2)**2*np.sin(x**2)+0.02*x  # calculate derivatives of state variable(s)
    return [Ydot]

def Plot_Result(*args):
    # produce the plot according to formatting criteria of problem
    xRange_Num, y_Num, xRange_Xct, y_Xct = args  # unpack args containing plottable arrays for numerical and exact solution
    plt.figure(figsize=(10, 6)) #create the plot size
    plt.plot(xRange_Xct, y_Xct, 'k-', label='Exact Solution') #plots the exact solution with a solid black line
    plt.plot(xRange_Num, y_Num, 'r^', label='Numerical') #plots the numerical solution with upwards red triangles
    #Plot and axes labeling
    plt.title("Numerical vs Exact Solution: $y'=(y-0.01x^2)^2\sin(x^2)+0.02x$")
    plt.xlabel('x')
    plt.ylabel('y')
    #Plot modifications
    ax = plt.gca() #gets the axes for modification
    ax.xaxis.set_major_formatter(ticker.StrMethodFormatter('{x:,.1f}')) #converts the int on the x-axis to floats, and have it be one decimal
    ax.tick_params(axis='both', direction='in', which='major', right = True, top = True) #puts the major axis tick marks on all sides, and has them facing inward
    plt.legend(loc='upper right') #plot legend in the upper-right-hand corner
    plt.xlim(0, 6)  # has the x-axis go from 0 to 6
    plt.ylim(0, 1)  # has the y-axis go from 0 to 1
    plt.show()
    pass

def main():
    """
    This function solves the initial value problem of problem 1 of exam 2, Spring 2023.
    y'=(y-0.01x**2)**2*sin(x**2)+0.02x
    y(0)=0.4
    It then plots the numerical solution and the exact solution according to the formatting criteria
    """
    xRange = np.arange(0, 5.0, 0.2)  # create a numpy array for the x range to evaluate numerical solution (h=0.2)
    xRange_xct = np.linspace(0,5,500)  # create a numpy array for the x range for the exact solution
    Y0 = [0.4] # create initial conditions
    sln = solve_ivp(ODE_System, [0,5], Y0, t_eval=xRange)  # numerically solve i.v.p. with default RK45 method
    xctSln = np.array([Exact(x) for x in xRange_xct])  # produce array of y values for exact solution
    Plot_Result(xRange,sln.y[0], xRange_xct, xctSln)  # call the plotting function to produce the required plot
    pass
# end region

# region function calls
if __name__ ==  "__main__":
    main()
# end region