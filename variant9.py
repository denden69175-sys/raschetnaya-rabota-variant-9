"""Вариант 9. Запуск: python variant9.py. Внешние библиотеки не нужны."""
import math


def sweep(a, b, c, d):
    """Решение трёхдиагональной системы методом прогонки."""
    # a, b, c — нижняя, главная и верхняя диагонали. d — правая часть.
    # На прямом ходе находим p и q из соотношения y[i] = p[i] * y[i+1] + q[i].
    p, q = [0.0] * len(b), [0.0] * len(b)
    p[0], q[0] = -c[0] / b[0], d[0] / b[0]
    for i in range(1, len(b)):
        z = b[i] + a[i] * p[i - 1]
        p[i] = -c[i] / z
        q[i] = (d[i] - a[i] * q[i - 1]) / z
    # В последней строке c[-1] = 0, поэтому обратный ход начинается с y[-1] = q[-1].
    y = q[:]
    for i in range(len(b) - 2, -1, -1):
        y[i] += p[i] * y[i + 1]
    return y


def residual(a, b, c, d, y):
    # Максимум |Ay − d| показывает, насколько точно решена дискретная система.
    # У первой строки a[0] = 0, у последней c[-1] = 0, поэтому внешние узлы не нужны.
    n = len(y) - 1
    return max(abs(a[i]*y[max(0, i-1)] + b[i]*y[i]
                   + c[i]*y[min(n, i+1)] - d[i]) for i in range(n+1))


def ode(n=10, fem=False):
    # Задание 1. Решаем y″ + 3y′ − y/x = x + 1 на одной сетке для МКР и МКЭ.
    h = 0.3 / n
    x = [1.2 + i*h for i in range(n+1)]
    a, b, c, d = ([0.0]*(n+1) for _ in range(4))
    if fem:
        # Вес w(x) = exp(3(x − 1,2)) переводит уравнение в форму
        # −(w y′)′ + w y/x = −w(x + 1). На каждом элементе берём две линейные функции формы.
        deriv = [-1/h, 1/h]
        for e in range(n):
            # Переносим два узла Гаусса с [−1, 1] на элемент [x[e], x[e+1]].
            for z in (-1/math.sqrt(3), 1/math.sqrt(3)):
                phi = [(1-z)/2, (1+z)/2]
                xx = x[e] + h*phi[1]
                w = math.exp(3*(xx-1.2))*h/2
                for j in range(2):
                    row = e+j
                    d[row] -= w*(xx+1)*phi[j]
                    # Суммируем локальные вклады в трёх диагоналях глобальной матрицы.
                    for k in range(2):
                        band = (a, b, c)[k-j+1]
                        band[row] += w*(deriv[j]*deriv[k]+phi[j]*phi[k]/xx)
        # Граничные члены слабой формы при y′(1,2) = 1 и y′(1,5) = 1/6 − 2y(1,5)/3.
        weight = math.exp(0.9)
        d[0] -= 1
        b[n] += 2*weight/3
        d[n] += weight/6
    else:
        # Слева используем разность вперёд для y′(1,2) = 1.
        b[0], c[0], d[0] = -1, 1, h
        # Внутри используем центральные разности для y′ и y″. Строки умножаем на h².
        for i in range(1, n):
            a[i], b[i], c[i], d[i] = 1-1.5*h, -2-h*h/x[i], 1+1.5*h, h*h*(x[i]+1)
        # Справа используем разность назад в условии 3y′(1,5) + 2y(1,5) = 0,5.
        a[n], b[n], d[n] = -3, 3+2*h, 0.5*h
    y = sweep(a, b, c, d)
    return x, y, (a, b, c, d), residual(a, b, c, d, y)


def ode_reference():
    # Для сравнения разлагаем решение в степенной ряд по s = x − 1,2.
    def coefficients(y0, v0, force):
        # После умножения ОДУ на x приравниваем коэффициенты при каждой степени s.
        c = [y0, v0]
        for n in range(45):
            f = force[n] if n < len(force) else 0
            c.append((f-(n+1)*(n+3.6)*c[n+1]-(3*n-1)*c[n])
                     /(1.2*(n+2)*(n+1)))
        return c

    def evaluate(c, s):
        return sum(v*s**k for k, v in enumerate(c))

    def right(c):
        # Значение левой части правого краевого условия при s = 0,3.
        derivative = [k*c[k] for k in range(1, len(c))]
        return 3*evaluate(derivative, 0.3)+2*evaluate(c, 0.3)

    # base даёт y′(1,2) = 1 и содержит правую часть x(x + 1) = 2,64 + 3,4s + s².
    # Добавляем однородное решение hom с y(1,2) = 1 и y′(1,2) = 0.
    # Подбираем его множитель, чтобы выполнить правое краевое условие.
    base = coefficients(0, 1, [2.64, 3.4, 1])
    hom = coefficients(1, 0, [])
    initial = (0.5-right(base))/right(hom)
    return lambda x: evaluate(base, x-1.2)+initial*evaluate(hom, x-1.2)


def heat(n=40, m=2000):
    # Задание 2. Для uₜ = 0,1uₓₓ строим сетку по пространству и времени.
    length, diffusivity = 0.5, 0.1
    h, tau = length/n, 10/m
    r = diffusivity*tau/h**2
    # В неявной схеме вторая производная по x берётся на новом слое.
    # Первая строка задаёт u(0,t), последняя — условие Робена с разностью назад.
    a = [0] + [-r]*(n-1) + [1]
    b = [1] + [1+2*r]*(n-1) + [-1+0.1*h]
    c = [0] + [-r]*(n-1) + [0]
    # При t = 0 используем профиль x/L. Правое условие с ним несовместимо в углу (L, 0).
    layers = [[i*h/length for i in range(n+1)]]
    rho = 0
    for j in range(1, m+1):
        t = j*tau
        # Внутренние значения берём с предыдущего слоя, краевые — в момент t.
        # Правая краевая строка умножена на h.
        d = [t/10] + layers[-1][1:-1] + [10*h*(t/10)**2]
        u = sweep(a, b, c, d)
        rho = max(rho, residual(a, b, c, d, u))
        layers.append(u)
    return layers, rho


def heat_reference():
    # Полином P(x,t) = P0(x) + t P1(x) + t² P2(x) удовлетворяет уравнению и краевым условиям.
    # После вычитания P остаётся задача с однородными краевыми условиями.
    def polynomial(lower, left, right):
        # Дважды интегрируем 0,1Pᵢ″ = lower. Свободный член задаёт левое условие.
        p = [left, 0] + [v/(0.1*(k+1)*(k+2)) for k, v in enumerate(lower)]
        robin = sum(v*(0.1*0.5**k - (k*0.5**(k-1) if k else 0))
                    for k, v in enumerate(p))
        # Коэффициент при x находим из правого условия. Для функции x оно даёт −1 + 0,1L.
        p[1] = (right-robin)/(-0.95)
        return p

    def evaluate(p, x):
        return sum(v*x**k for k, v in enumerate(p))

    # Приравниваем степени t и последовательно решаем 0,1P₂″ = 0, 0,1P₁″ = 2P₂, 0,1P₀″ = P₁.
    p2 = polynomial([], 0, 0.1)
    p1 = polynomial([2*v for v in p2], 0.1, 0)
    p0 = polynomial(p1, 0, 0)
    modes = []
    steps = 2000
    dx = 0.5/steps
    xs = [i*dx for i in range(steps+1)]
    # Заранее умножаем остаток начального профиля 2x − P₀(x) на веса формулы Симпсона.
    weights = [(1 if i in (0, steps) else (4 if i % 2 else 2))
               *(2*x-evaluate(p0, x))*dx/3 for i, x in enumerate(xs)]
    for k in range(40):
        # Ищем положительные корни μ cos(μL) − 0,1 sin(μL) = 0 делением пополам.
        # Знак функции вблизи левого конца интервала чередуется с номером k.
        lo, hi = 2*k*math.pi, (2*k+1)*math.pi
        for _ in range(55):
            mid = (lo+hi)/2
            value = mid*math.cos(mid/2)-0.1*math.sin(mid/2)
            if (-1)**k * value > 0:
                lo = mid
            else:
                hi = mid
        mu = (lo+hi)/2
        # Коэффициент ряда — проекция начального остатка на sin(μx) с делением на ∫ sin²(μx) dx.
        norm = 0.25-math.sin(mu)/(4*mu)
        coef = sum(w*math.sin(mu*x) for w, x in zip(weights, xs))/norm
        modes.append((mu, coef))

    def exact(x, t):
        # На начальном слое возвращаем заданный профиль. При t > 0 каждая мода экспоненциально затухает.
        if t == 0:
            return 2*x
        return (evaluate(p0, x) + t*evaluate(p1, x) + t*t*evaluate(p2, x)
                + sum(v*math.sin(mu*x)*math.exp(-0.1*mu*mu*t) for mu, v in modes))

    return exact


if __name__ == '__main__':
    # Сравниваем МКР, МКЭ и степенной ряд во всех узлах сетки ОДУ.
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
    # Для задачи теплопроводности печатаем выбранные временные слои и узлы по x.
    for j in (0, 1, 200, 400, 1000, 2000):
        for i in (0, 10, 20, 30, 40):
            print(f'{j*.005:.3f} {i*.0125:.3f} {u[j][i]:.8f} '
                  f'{exact_heat(i*.0125, j*.005):.8f}')
    print(f'Heat residual: {rho:.3e}')

