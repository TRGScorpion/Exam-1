"""Solves an ode via the improved Euler method, and the Runge-Kutta method."""

def func(x, y):
    """Ode function of y'' - y = x
    :param x: x value
    :param y: y value"""
    y1, y2 = y #unkacks the y and y prime from user input
    dy1 = y2
    dy2 = x + y1
    return [dy1, dy2]

def ImpEuler(x,y,h):
    """Performs a single step of the Improved Euler method
    :param x: x value
    :param y: y value
    :param h: step size"""
    k1 = func(x, y) #calls func at (x,y)
    # Predictor step
    yStar = [y[i] + h * k1[i] for i in range(len(y))] #y*n+1 = yn + hf(xn,yn)
    k2 = func(x + h, yStar) #calls func with the predictor y and an incremented x value
    # Corrector step
    yn1 = [y[i] + (h / 2) * (k1[i] + k2[i]) for i in range(len(y))] #yn+1 = yn +1/2h[f(xn,yn) + f(xn+1,y*n+1)]
    return yn1

def RungeKutta(x, y, h):
    """Performs a single step of the 4th-order Runge-Kutta method
    :param x: x value
    :param y: y value
    :param h: step size"""
    k1 = func(x, y) #calls func at (x,y)
    k2 = func(x + h/2, [y[i] + h/2 * k1[i] for i in range(len(y))]) #f(xn + 1/2h, yn +1/2k1)
    k3 = func(x + h/2, [y[i] + h/2 * k2[i] for i in range(len(y))]) #f(xn + 1/2h, yn +1/2k2)
    k4 = func(x + h, [y[i] + h * k3[i] for i in range(len(y))]) #f(xn + h, yn + k3)
    yn1 = [y[i] + (h/6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(len(y))] #yn+1 = yn + 1/6(k1 + 2k2 + 2k3 + k4)
    return yn1


def main():
    """For solving problem 4 on exam."""
    #User inputs
    print("For the initial value problem y'' - y = x")
    y0 = float(input("Enter the value of y at x=0: "))
    yp0 = float(input("Enter the value of y' at x=0: "))
    h = float(input("Enter the step size for the numerical solution: "))
    #Computing results
    while True:
        Xtarg = float(input("At what value of x do you want to know y and y'? "))

        #Reset state for each method calculation
        steps = int(round(Xtarg / h)) #gets the number of steps required to reach the target x

        #Improved Euler Calculation
        Xie, Yie = 0.0, [y0, yp0] #initilize x and y for improved euler
        for _ in range(steps): #runs improved euler until the target x is reached
            Yie = ImpEuler(Xie, Yie, h)
            Xie += h

        #Runge-Kutta Calculation
        Xrk, Yrk = 0.0, [y0, yp0] #initilize x and y for runge-kutta
        for _ in range(steps): #runs runge-kutta until the target x is reached
            Yrk = RungeKutta(Xrk, Yrk, h)
            Xrk += h
        #Print results
        print(f"\nAt x={Xtarg:.3f}")
        print(f"For the Improved Euler method: y={Yie[0]:.3f}, and y'={Yie[1]:.3f}")
        print(f"For the Runge-Kutta method: y={Yrk[0]:.3f}, and y'={Yrk[1]:.3f}")
        #Ask to continue
        cont = input("\nDo you want to compute at a different x? (Y/N): ").strip().upper() #makes the answer uppercase
        if cont != 'Y':
            break
# region function calls
if __name__ ==  "__main__":
    main()
# end region