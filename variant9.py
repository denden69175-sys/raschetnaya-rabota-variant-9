"""Расчётная работа, вариант 9. Запуск: python variant9.py."""
import argparse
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


def solution_figures(x, fd, fe, reference, heat_x, layers, tau):
    """Построить график для ОДУ и профили решения уравнения теплопроводности."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator

    with plt.rc_context({
        'font.family': 'DejaVu Sans',
        'font.size': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#7d8790',
        'axes.labelcolor': '#242b32',
        'axes.titleweight': 'bold',
        'grid.color': '#c5cdd4',
        'grid.alpha': 0.6,
        'legend.frameon': False,
    }):
        ode_figure, ode_ax = plt.subplots(figsize=(8.5, 5), layout='constrained')
        ode_ax.plot(x, reference, color='#273747', linewidth=2.1, label='Степенной ряд')
        ode_ax.plot(
            x, fd, color='#be4c23', linestyle='--', marker='o', markersize=4.5,
            label='Метод конечных разностей',
        )
        ode_ax.plot(
            x, fe, color='#16748a', linestyle='none', marker='s', markersize=5,
            markerfacecolor='white', markeredgewidth=1.3, label='Метод конечных элементов',
        )
        ode_ax.set(title='Краевая задача для ОДУ', xlabel='x', ylabel='y(x)')
        ode_ax.legend(loc='upper left')

        heat_figure, heat_ax = plt.subplots(figsize=(8.5, 5), layout='constrained')
        profiles = (
            (0, '#4d5b6b', 'o', ':'),
            (1, '#157a9c', 's', '-'),
            (2, '#6d4d9b', '^', '-'),
            (5, '#22815d', 'D', '-'),
            (10, '#b64432', 'v', '-'),
        )
        plotted = set()
        for seconds, color, marker, linestyle in profiles:
            j = min(round(seconds / tau), len(layers) - 1)
            if j in plotted:
                continue
            plotted.add(j)
            time_label = f'{j * tau:g}'.replace('.', ',')
            heat_ax.plot(
                heat_x, layers[j], color=color, linestyle=linestyle, linewidth=1.8,
                marker=marker, markersize=4.4, markerfacecolor='white',
                markevery=max(1, (len(heat_x) - 1) // 8), label=f'{time_label} с',
            )
        heat_ax.set(
            title='Профили решения уравнения теплопроводности',
            xlabel='x, м', ylabel='u(x, t)',
        )
        heat_ax.legend(title='Время', loc='lower left', ncol=2)

        for ax in (ode_ax, heat_ax):
            ax.xaxis.set_minor_locator(AutoMinorLocator())
            ax.grid(axis='both', which='major')
            ax.set_axisbelow(True)

    return ode_figure, heat_figure


def number(value, digits=8):
    """Записать число с десятичной запятой."""
    return f'{value:.{digits}f}'.replace('.', ',')


def section(title):
    print(f'\n{title}\n{"=" * len(title)}')


def table(title, headers, rows):
    """Напечатать таблицу с шириной столбцов по содержимому."""
    rows = [tuple(str(value) for value in row) for row in rows]
    widths = [max(len(value) for value in column) for column in zip(headers, *rows)]
    rule = '+' + '+'.join('-' * (width + 2) for width in widths) + '+'

    def line(values):
        return '| ' + ' | '.join(f'{v:>{w}}' for v, w in zip(values, widths)) + ' |'

    print('\n' + title)
    print(rule)
    print(line(headers))
    print(rule)
    for row in rows:
        print(line(row))
    print(rule)


def report_ode():
    section('Задание 1. Краевая задача для ОДУ')
    print("Уравнение  y'' + 3y' - y/x = x + 1,   1,2 <= x <= 1,5")
    print("Условия    y'(1,2) = 1,   3y'(1,5) + 2y(1,5) = 0,5")
    print('Сетка      10 шагов, 11 узлов, h = 0,03')

    x, fd, fd_system, rfd = ode()
    _, fe, fe_system, rfe = ode(fem=True)
    reference = ode_reference()
    series = [reference(xi) for xi in x]
    fd_errors = [abs(yi - ref) for yi, ref in zip(fd, series)]
    fe_errors = [abs(yi - ref) for yi, ref in zip(fe, series)]

    print('\nМКР использует центральные разности внутри и односторонние на краях.')
    print('МКЭ использует линейные элементы и двухточечную квадратуру Гаусса.')
    print('Обе системы решаются прогонкой. Эталон — степенной ряд до степени 46.')
    headers = ('i', 'x', 'a', 'b', 'c', 'd')
    for title, system, indices in (
        ('Таблица 1. Коэффициенты системы МКР', fd_system, range(len(x))),
        ('Таблица 2. Крайние и средняя строки системы МКЭ', fe_system, (0, 5, 10)),
    ):
        table(title, headers, [
            (i, number(x[i], 2), *(number(diag[i], 6) for diag in system))
            for i in indices
        ])

    table('Таблица 3. Решения и абсолютные ошибки в узлах',
          ('x', 'МКР', 'МКЭ', 'Ряд', 'Ошибка МКР', 'Ошибка МКЭ'), [
              (number(xi, 2), *(number(value) for value in values))
              for xi, *values in zip(x, fd, fe, series, fd_errors, fe_errors)
          ])
    for name, errors, res in (('МКР', fd_errors, rfd), ('МКЭ', fe_errors, rfe)):
        index = max(range(len(x)), key=errors.__getitem__)
        print(f'{name}   Макс. ошибка {number(errors[index])} при x = {number(x[index], 2)}'
              f'   Невязка {res:.2e}')
    return x, fd, fe, series


def report_heat():
    section('Задание 2. Уравнение теплопроводности')
    print('Уравнение  u_t = 0,1 u_xx,   0 <= x <= 0,5,   0 <= t <= 10')
    print('Условия    u(x,0) = 2x,   u(0,t) = t/10,   -u_x(0,5,t) + 0,1u(0,5,t) = 0,1t^2')
    n, m = 40, 2000
    h, tau = 0.5/n, 10/m
    r = 0.1*tau/h**2
    print(f'Сетка      N = {n}, M = {m}, h = {number(h, 4)} м, '
          f'шаг времени = {number(tau, 3)} с, r = {number(r, 1)}')
    print('На каждом слое прогонка решает неявную схему. Эталон — ряд Фурье из 40 мод.')

    layers, rho = heat(n, m)
    x = [i*h for i in range(n+1)]
    reference = heat_reference()
    sample_i = (0, 10, 20, 30, 40)
    sample_j = (0, 1, 200, 400, 1000, 2000)
    headers = ('t, с', *(f'x = {number(x[i], 3)}' for i in sample_i))
    table('Таблица 4. Численное решение в выбранных точках', headers, [
        (number(j*tau, 3), *(number(layers[j][i], 6) for i in sample_i))
        for j in sample_j
    ])
    table('Таблица 5. Абсолютная ошибка относительно ряда Фурье', headers, [
        (number(j*tau, 3), *(number(abs(layers[j][i] - reference(x[i], j*tau)), 6)
                             for i in sample_i))
        for j in sample_j
    ])

    # Сравниваем основную и сгущённую сетки на одном и том же последнем слое t = 10.
    fine, _ = heat(2*n, 2*m)
    convergence = []
    for intervals, steps, last_layer in ((n, m, layers[-1]), (2*n, 2*m, fine[-1])):
        dx = 0.5 / intervals
        error = max(abs(value - reference(i*dx, 10)) for i, value in enumerate(last_layer))
        convergence.append((intervals, steps, dx, 10/steps, error))
    table('Таблица 6. Сгущение сетки (t = 10 с)',
          ('N', 'M', 'h, м', 'Шаг времени, с', 'Макс. ошибка'), [
              (nx, nt, number(dx, 5), number(dt, 4), number(error))
              for nx, nt, dx, dt, error in convergence
          ])
    reduction = convergence[0][-1] / convergence[1][-1]
    print(f'При сгущении сетки ошибка снизилась в {number(reduction, 2)} раза.')
    print(f'В точке x = 0,5 м при t = 10 с  |  схема {number(layers[-1][-1])}'
          f'  |  ряд {number(reference(0.5, 10))}')
    print(f'Максимальная невязка по временным слоям {rho:.2e}')
    return x, layers, tau


def main():
    parser = argparse.ArgumentParser(description='Расчётная работа по вычислительной механике, вариант 9.')
    parser.add_argument('--no-plots', action='store_true', help='вывести таблицы без открытия графиков')
    args = parser.parse_args()
    print('РАСЧЁТНАЯ РАБОТА / ВАРИАНТ 9')
    ode_data = report_ode()
    heat_data = report_heat()
    if args.no_plots:
        return

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        if error.name != 'matplotlib':
            raise
        parser.exit(1, '\nДля построения графиков установите Matplotlib командой python -m pip install matplotlib\n')

    ode_figure, heat_figure = solution_figures(*ode_data, *heat_data)
    ode_figure.canvas.manager.set_window_title('Вариант 9. Задание 1')
    heat_figure.canvas.manager.set_window_title('Вариант 9. Задание 2')
    print('\nГрафики открываются в двух окнах. Закройте их, чтобы завершить программу.', flush=True)
    plt.show()


if __name__ == '__main__':
    main()
