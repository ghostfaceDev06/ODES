import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def euler_pass(f,x,Y,h):
    # Perform a single step of Euler's method.
    # f : right-hand side of Y' = f(x, Y), returns a vector [y', y'']
    # x : current point
    # Y : current state vector [y, y']
    # h : step size
    # Returns the state vector at x + h.
    return Y + h * f(x,Y)

def euler(f,x,Y0,h):
    # Solve an initial value problem on a grid using Euler's method.
    # x  : vector of N+1 equally spaced points
    # Y0 : initial condition [y(a), y'(a)]
    # Returns a (2, N+1) array: row 0 is y, row 1 is y'.
    N = len(x) - 1
    Y = np.zeros((2,N+1)) # each column stores [y, y'] at one point
    Y[:,0] = Y0           # set the initial condition

    for i in range(N):
        Y[:,i+1] = euler_pass(f,x[i],Y[:,i],h) # advance one step
    
    return Y

def linear__shooting(f_u,f_v,a,b,alpha,beta,N):
    """Solve the linear BVP y'' = p(x)y' + q(x)y + r(x),
    with y(a) = alpha and y(b) = beta, by the linear shooting method.

    f_u : system for u (full equation, includes r(x))
    f_v : system for v (homogeneous equation, without r(x))
    Returns the grid x, the solution y, and the arrays u and v.
    """
    h = (b-a)/N                     # step size
    x = np.linspace(a,b,N+1)        # grid with N+1 points

    u = euler(f_u,x,[alpha,0],h)      # u(a) = alpha, u'(a) = 0
    v = euler(f_v,x,[0,1],h)          # v(a) = 0,     v'(a) = 1

    c = (beta - u[0,N]) / v[0,N]    # choose c so that y(b) = beta
    y = u[0,:] + c*v[0,:]           # y = u + c*v (only the y row is used)

    return x,y,u,v

#a = x0, b = xf
a, b = 0, np.pi/2

#alpha = y0, beta = yf
alpha, beta = -0.3, -0.1

#Our ODE: y" = y' + 2y + cos(x) 
# with p = 1, q = 2 , r = cos(x)
p = lambda x: 1
q = lambda x: 2
r = lambda x: np.cos(x)

# u system: Y = [u, u'] -> [u', p(x)u' + q(x)u + r(x)]
f_u = lambda x,Y: np.array([Y[1],p(x)*Y[1] + q(x)*Y[0] + r(x)])

# v system: same as u, but without the non-homogeneous term r(x)
f_v = lambda x,Y: np.array([Y[1], p(x)*Y[1] + q(x)*Y[0]])

#Analytic ODE: -1/10(sin(x) + 3cos(x))
y_original = lambda x: (-1/10)*(np.sin(x) + 3*np.cos(x))

#Creating dictionary to keep informations and a list of N to compare 
list_of_N = [4,8,16,32,64]
results = {}

for N in list_of_N:
    #Calling linear__shooting()
    x, y_numeric, u, v = linear__shooting(f_u,f_v,a,b,alpha,beta,N)

    #Calculing analytic solution 
    y_exact = y_original(x)

    #Calculing absolute error
    abs_error = np.abs(y_exact - y_numeric)

    #Calculing relative error
    rel_error = abs_error/np.abs(y_numeric)
    if y_numeric[0] == 0: rel_error[0] = 0

    #Add N's results on the dictionary 
    data = {
        'x':x,
        'u':u[0,:],
        'v':v[0,:],
        'y exact': y_exact,
        'y numeric': y_numeric,
        'absolute error': abs_error,
        'relative error': rel_error
    }

    #Creating Dataframe
    df = pd.DataFrame(data)
    results[N] = df
    

#Outupt of DataFrame
pd.set_option('display.float_format', lambda x: f'{x:.8f}') #8 houses of precision 
for N,df in results.items():
    print("="*60)
    print(f'N = {N}')
    print("="*60)
    print(df.to_string())
    print()

#Plot graphic

#Calculing until x and y for graphic
until_x = np.linspace(a,b,200)
until_y = y_original(until_x)
plt.plot(until_x,until_y,'k-',linewidth=2.0,label='Exact', zorder=1)

#Creating the dictionary for colors to see better a comparision on the graphic
colors = ['darkblue','royalblue','blue','dodgerblue','skyblue']

for k,(N,df) in enumerate(results.items()):
    plt.plot(df['x'],df['y numeric'],linestyle='-',linewidth=1.5,color=colors[k],zorder=2,label=f'N={N}')

plt.xlabel('x')
plt.ylabel('Value of y')
plt.title('Comparation: Linear Shooting x Exact Solve')
plt.legend(loc='best')
plt.grid(True,alpha=0.3)

plt.show()