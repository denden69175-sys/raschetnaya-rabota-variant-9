"""Вариант 9. Запуск: python variant9.py. Внешние библиотеки не нужны."""
import math


def sweep(a, b, c, d):
    """Решение трёхдиагональной системы методом прогонки."""
    p, q = [0.0] * len(b), [0.0] * len(b)
    p[0], q[0] = -c[0] / b[0], d[0] / b[0]
    for i in range(1, len(b)):
        z = b[i] + a[i] * p[i - 1]
        p[i] = -c[i] / z
        q[i] = (d[i] - a[i] * q[i - 1]) / z
    y = q[:]
    for i in range(len(b) - 2, -1, -1):
        y[i] += p[i] * y[i + 1]
    return y


def residual(a, b, c, d, y):
    n = len(y) - 1
    return max(abs(a[i]*y[max(0, i-1)] + b[i]*y[i]
                   + c[i]*y[min(n, i+1)] - d[i]) for i in range(n+1))


def ode(n=10, fem=False):
    h = 0.3 / n
    x = [1.2 + i*h for i in range(n+1)]
    a, b, c, d = ([0.0]*(n+1) for _ in range(4))
    if fem:
        # Сборка локальных матриц с двухточечной квадратурой Гаусса.
        deriv = [-1/h, 1/h]
        for e in range(n):
            for z in (-1/math.sqrt(3), 1/math.sqrt(3)):
                phi = [(1-z)/2, (1+z)/2]
                xx = x[e] + h*phi[1]
                w = math.exp(3*(xx-1.2))*h/2
                for j in range(2):
                    row = e+j
                    d[row] -= w*(xx+1)*phi[j]
                    for k in range(2):
                        band = (a, b, c)[k-j+1]
                        band[row] += w*(deriv[j]*deriv[k]+phi[j]*phi[k]/xx)
        weight = math.exp(0.9)
        d[0] -= 1
        b[n] += 2*weight/3
        d[n] += weight/6
    else:
        b[0], c[0], d[0] = -1, 1, h
        for i in range(1, n):
            a[i], b[i], c[i], d[i] = 1-1.5*h, -2-h*h/x[i], 1+1.5*h, h*h*(x[i]+1)
        a[n], b[n], d[n] = -3, 3+2*h, 0.5*h
    y = sweep(a, b, c, d)
    return x, y, (a, b, c, d), residual(a, b, c, d, y)


def ode_reference():
    def coefficients(y0, v0, force):
        c = [y0, v0]
        for n in range(45):
            f = force[n] if n < len(force) else 0
            c.append((f-(n+1)*(n+3.6)*c[n+1]-(3*n-1)*c[n])
                     /(1.2*(n+2)*(n+1)))
        return c

    def evaluate(c, s):
        return sum(v*s**k for k, v in enumerate(c))

    def right(c):
        derivative = [k*c[k] for k in range(1, len(c))]
        return 3*evaluate(derivative, 0.3)+2*evaluate(c, 0.3)

    base = coefficients(0, 1, [2.64, 3.4, 1])
    hom = coefficients(1, 0, [])
    initial = (0.5-right(base))/right(hom)
    return lambda x: evaluate(base, x-1.2)+initial*evaluate(hom, x-1.2)


def heat(n=40, m=2000):
    length, diffusivity = 0.5, 0.1
    h, tau = length/n, 10/m
    r = diffusivity*tau/h**2
    a = [0] + [-r]*(n-1) + [1]
    b = [1] + [1+2*r]*(n-1) + [-1+0.1*h]
    c = [0] + [-r]*(n-1) + [0]
    layers = [[i*h/length for i in range(n+1)]]
    rho = 0
    for j in range(1, m+1):
        t = j*tau
        d = [t/10] + layers[-1][1:-1] + [10*h*(t/10)**2]
        u = sweep(a, b, c, d)
        rho = max(rho, residual(a, b, c, d, u))
        layers.append(u)
    return layers, rho


def heat_reference():
    # P(x,t) = P0(x) + t P1(x) + t² P2(x).
    def polynomial(lower, left, right):
        p = [left, 0] + [v/(0.1*(k+1)*(k+2)) for k, v in enumerate(lower)]
        robin = sum(v*(0.1*0.5**k - (k*0.5**(k-1) if k else 0))
                    for k, v in enumerate(p))
        p[1] = (right-robin)/(-0.95)
        return p

    def evaluate(p, x):
        return sum(v*x**k for k, v in enumerate(p))

    p2 = polynomial([], 0, 0.1)
    p1 = polynomial([2*v for v in p2], 0.1, 0)
    p0 = polynomial(p1, 0, 0)
    modes = []
    steps = 2000
    dx = 0.5/steps
    xs = [i*dx for i in range(steps+1)]
    weights = [(1 if i in (0, steps) else (4 if i % 2 else 2))
               *(2*x-evaluate(p0, x))*dx/3 for i, x in enumerate(xs)]
    for k in range(40):
        lo, hi = 2*k*math.pi, (2*k+1)*math.pi
        for _ in range(55):
            mid = (lo+hi)/2
            value = mid*math.cos(mid/2)-0.1*math.sin(mid/2)
            if (-1)**k * value > 0:
                lo = mid
            else:
                hi = mid
        mu = (lo+hi)/2
        norm = 0.25-math.sin(mu)/(4*mu)
        coef = sum(w*math.sin(mu*x) for w, x in zip(weights, xs))/norm
        modes.append((mu, coef))

    def exact(x, t):
        if t == 0:
            return 2*x
        return (evaluate(p0, x) + t*evaluate(p1, x) + t*t*evaluate(p2, x)
                + sum(v*math.sin(mu*x)*math.exp(-0.1*mu*mu*t) for mu, v in modes))

    return exact


if __name__ == '__main__':
    x, fd, _, rfd = ode()
    _, fe, _, rfe = ode(fem=True)
    exact = ode_reference()
    print('ODE: x, finite differences, finite elements, reference')
    for xi, fdi, fei in zip(x, fd, fe):
        print(f'{xi:.2f} {fdi:.8f} {fei:.8f} {exact(xi):.8f}')
    print(f'ODE residuals: {rfd:.3e}, {rfe:.3e}')
    u, rho = heat()
    exact_heat = heat_reference()
    print('Heat: t, x, numerical value, reference')
    for j in (0, 1, 200, 400, 1000, 2000):
        for i in (0, 10, 20, 30, 40):
            print(f'{j*.005:.3f} {i*.0125:.3f} {u[j][i]:.8f} '
                  f'{exact_heat(i*.0125, j*.005):.8f}')
    print(f'Heat residual: {rho:.3e}')

