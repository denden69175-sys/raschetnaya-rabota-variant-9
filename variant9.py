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


def fem_element(start, h):
    """Посчитать локальную матрицу Галёркина и правую часть двумя узлами Гаусса."""
    matrix = [[0.0, 0.0], [0.0, 0.0]]
    load = [0.0, 0.0]
    deriv = (-1/h, 1/h)
    for z in (-1/math.sqrt(3), 1/math.sqrt(3)):
        phi = ((1-z)/2, (1+z)/2)
        x = start + h*phi[1]
        weight = h/2
        for i in range(2):
            load[i] -= weight*(x+1)*phi[i]
            for j in range(2):
                integrand = deriv[i]*deriv[j] - 3*phi[i]*deriv[j] + phi[i]*phi[j]/x
                matrix[i][j] += weight*integrand
    return matrix, load


def ode(n=10, fem=False):
    # Задание 1. Решаем y″ + 3y′ − y/x = x + 1 на одной сетке для МКР и МКЭ.
    h = 0.3 / n
    x = [1.2 + i*h for i in range(n+1)]
    a, b, c, d = ([0.0]*(n+1) for _ in range(4))
    if fem:
        # Суммируем локальные вклады по общим узлам.
        for e in range(n):
            matrix, load = fem_element(x[e], h)
            for i in range(2):
                d[e+i] += load[i]
                for j in range(2):
                    band = (a, b, c)[j-i+1]
                    band[e+i] += matrix[i][j]
        # Граничные члены слабой формы при y′(1,2) = 1 и y′(1,5) = 1/6 − 2y(1,5)/3.
        d[0] -= 1
        b[n] += 2/3
        d[n] += 1/6
    else:
        if n < 2:
            raise ValueError('Для трёхточечных краевых формул нужны хотя бы два интервала')
        # Внутри используем центральные разности для y′ и y″. Строки умножаем на h².
        for i in range(1, n):
            a[i], b[i], c[i], d[i] = 1-1.5*h, -2-h*h/x[i], 1+1.5*h, h*h*(x[i]+1)
        # Краевые формулы второго порядка содержат y[2] и y[n-2].
        # Исключаем их с помощью соседних внутренних строк, чтобы применить прогонку.
        b[0], c[0], d[0] = -3 + a[1]/c[1], 4 + b[1]/c[1], 2*h + d[1]/c[1]
        a[n] = -4 - b[n-1]/a[n-1]
        b[n] = 3 + 4*h/3 - c[n-1]/a[n-1]
        d[n] = h/3 - d[n-1]/a[n-1]
    y = sweep(a, b, c, d)
    rho = residual(a, b, c, d, y)
    if not fem:
        original_left = -3*y[0] + 4*y[1] - y[2] - 2*h
        original_right = y[n-2] - 4*y[n-1] + (3 + 4*h/3)*y[n] - h/3
        rho = max(rho, abs(original_left), abs(original_right))
    return x, y, (a, b, c, d), rho


def polynomial_value(coefficients, x):
    return sum(value*x**k for k, value in enumerate(coefficients))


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

    def right(c):
        # Значение левой части правого краевого условия при s = 0,3.
        derivative = [k*c[k] for k in range(1, len(c))]
        return 3*polynomial_value(derivative, 0.3) + 2*polynomial_value(c, 0.3)

    # base даёт y′(1,2) = 1 и содержит правую часть x(x + 1) = 2,64 + 3,4s + s².
    # Добавляем однородное решение hom с y(1,2) = 1 и y′(1,2) = 0.
    # Подбираем его множитель, чтобы выполнить правое краевое условие.
    base = coefficients(0, 1, [2.64, 3.4, 1])
    hom = coefficients(1, 0, [])
    initial = (0.5-right(base))/right(hom)
    return lambda x: polynomial_value(base, x-1.2) + initial*polynomial_value(hom, x-1.2)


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
               *(2*x-polynomial_value(p0, x))*dx/3 for i, x in enumerate(xs)]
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
        return (polynomial_value(p0, x) + t*polynomial_value(p1, x) + t*t*polynomial_value(p2, x)
                + sum(v*math.sin(mu*x)*math.exp(-0.1*mu*mu*t) for mu, v in modes))

    return exact


def format_plot_tick(value, _):
    return f'{value:g}'.replace('.', ',').replace('-', '−')


def ode_comparison_figure(x, fd, fe, reference):
    """Показать решения и их знаковые отклонения во всех узлах."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

    figure, (ax, errors) = plt.subplots(
        nrows=2, figsize=(8.8, 3.55), sharex=True, layout='constrained',
        gridspec_kw={'height_ratios': (1.85, 1)},
    )
    dense_x = np.linspace(x[0], x[-1], 401)
    ax.plot(
        dense_x, [reference(xi) for xi in dense_x], 'k--', linewidth=1.5,
        label='Аналитическое решение', zorder=5,
    )
    reference_nodes = [reference(xi) for xi in x]
    for values, style, color, label in (
        (fd, 'o-', '#1f77b4', 'МКР'),
        (fe, 's:', '#e67700', 'МКЭ'),
    ):
        ax.plot(x, values, style, color=color, linewidth=2.2, markersize=4.4,
                label=label, zorder=3)
        delta = [value - exact for value, exact in zip(values, reference_nodes)]
        errors.plot(x, delta, style, color=color, linewidth=1.75, markersize=3.6,
                    zorder=3)

    ax.set_title('Решение краевой задачи', fontsize=13, fontweight='semibold')
    ax.set_ylabel('y(x)', fontsize=11)
    ax.legend(loc='upper left', handlelength=2.8, fontsize=10.4)
    errors.set_title('Отклонение в узлах (численное − аналитическое)', fontsize=10.6)
    errors.set_ylabel('Δy (10⁻⁴)', fontsize=10.7)
    errors.set_xlabel('x', fontsize=11)
    errors.axhline(0, color='#687986', linewidth=0.9, zorder=2)

    x_span = x[-1] - x[0]
    ax.set_xlim(x[0] - 0.02*x_span, x[-1] + 0.02*x_span)
    errors.xaxis.set_major_locator(FixedLocator([x[0] + i*x_span/3 for i in range(4)]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    errors.yaxis.set_major_locator(MaxNLocator(nbins=3))
    decimal_comma = FuncFormatter(lambda value, _: f'{value:.2f}'.replace('.', ','))
    errors.xaxis.set_major_formatter(decimal_comma)
    ax.yaxis.set_major_formatter(decimal_comma)
    # Масштабируем только подписи шкалы, сохраняя исходные разности на графике.
    errors.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f'{value*1e4:g}'.replace('.', ',').replace('-', '−')
    ))
    for panel in (ax, errors):
        panel.spines[['top', 'right']].set_visible(False)
        panel.tick_params(labelsize=10, colors='#354755')
        panel.grid(color='#d7dfe4', linewidth=0.67)
        panel.set_axisbelow(True)
    figure.align_ylabels()
    return figure


def heat_profile_figure(heat_x, layers, tau, reference):
    """Показать профили и их разность во всех узлах расчётной сетки."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    figure, (ax, ax_error) = plt.subplots(
        2, 1, figsize=(7.1, 4.45), sharex=True, layout='constrained',
        gridspec_kw={'height_ratios': (2, 1)},
    )
    styles = (
        (0, '#7bb1d8', '#1f77b4', 'o'),
        (1, '#ffb36e', '#c85700', 's'),
        (2, '#8bc68a', '#1d721e', '^'),
        (5, '#ec8684', '#b32227', 'D'),
        (10, '#c3a9dc', '#6f4298', 'v'),
    )
    dash = (0, (5, 4))
    time_handles = []
    plotted = set()
    marker_step = max(1, (len(heat_x) - 1) // 5)
    dense_x = np.linspace(heat_x[0], heat_x[-1], 401)
    for profile, (seconds, light, dark, marker) in enumerate(styles):
        j = min(round(seconds / tau), len(layers) - 1)
        if j in plotted:
            continue
        plotted.add(j)
        t = j * tau
        numerical = layers[j]
        analytical = [reference(x, t) for x in dense_x]
        difference = [value - reference(x, t) for x, value in zip(heat_x, numerical)]
        markers = dict(marker=marker, markerfacecolor='white',
                       markevery=(profile % marker_step, marker_step))
        ax.plot(heat_x, numerical, color=light, linewidth=3.1, zorder=3)
        ax.plot(dense_x, analytical, color=dark, linewidth=1.5, linestyle=dash, zorder=4)
        ax.plot(heat_x, numerical, color=dark, linestyle='none', markersize=4.2, zorder=5, **markers)
        ax_error.plot(heat_x, difference, color=dark, linewidth=1.4, markersize=3.4, zorder=3, **markers)
        label = f'{t:g}'.replace('.', ',') + ' с'
        time_handles.append(Line2D(
            [], [], color=dark, marker=marker, markerfacecolor='white',
            markersize=4.5, linewidth=1.1, label=label,
        ))

    ax.set_title('Профили решения уравнения теплопроводности', fontsize=12, fontweight='bold')
    ax.set_ylabel('u(x, t)')
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.legend(
        handles=[
            Line2D([], [], color='#7a8d9f', linewidth=3.1, label='Численное решение'),
            Line2D([], [], color='#293541', linestyle=dash, linewidth=1.5, label='Аналитическое решение'),
        ],
        loc='lower left', frameon=False, handlelength=3.3, fontsize=9.5,
    )

    ax_error.axhline(0, color='#8a969f', linewidth=1.9, linestyle='--', zorder=2)
    ax_error.set_title('Разность «численное − аналитическое»', loc='left', fontsize=10)
    ax_error.set(xlabel='x, м', ylabel='Δu')
    ax_error.margins(x=0.025, y=0.15)
    ax_error.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax_error.xaxis.set_major_formatter(format_plot_tick)
    figure.legend(handles=time_handles, loc='outside lower center', ncols=len(time_handles),
                  frameon=False, fontsize=9.5, columnspacing=1.5)

    for axis in (ax, ax_error):
        axis.yaxis.set_major_formatter(format_plot_tick)
        axis.tick_params(labelsize=9.5, pad=2)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(color='#d6dce2', linewidth=0.65)
        axis.set_axisbelow(True)

    return figure


def heat_surface(heat_x, layers, tau, reference):
    """Сравнить численную поверхность и аналитическую сетку на общих осях."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, MaxNLocator

    # Для рисунка берём часть рассчитанных слоёв вместе с концами интервала.
    rows = np.linspace(0, len(layers) - 1, num=min(71, len(layers)), dtype=int)
    times = rows * tau
    x_mesh, t_mesh = np.meshgrid(heat_x, times)
    numerical = np.asarray([layers[j] for j in rows])
    analytical = np.asarray([[reference(x, t) for x in heat_x] for t in times])
    difference = np.abs(numerical - analytical)
    # Цвет ячейки задаёт средняя абсолютная разность в её четырёх вершинах.
    cell_difference = (difference[:-1, :-1] + difference[1:, :-1]
                       + difference[:-1, 1:] + difference[1:, 1:]) / 4
    color_scale = Normalize(vmin=0.0, vmax=max(difference.max(), np.finfo(float).eps))
    palette = LinearSegmentedColormap.from_list('heat_error', ('#faf0ce', '#efbe69', '#c87737'))
    mesh_steps = {
        'rstride': max(1, (len(rows) - 1) // 10),
        'cstride': max(1, (len(heat_x) - 1) // 5),
    }

    dashed_color = '#172d44'
    dashes = (0, (4.4, 3.2))
    figure = plt.figure(figsize=(7.1, 4.55), layout='constrained')
    ax = figure.add_subplot(projection='3d', computed_zorder=False)
    ax.plot_surface(
        x_mesh, t_mesh, numerical,
        facecolors=palette(color_scale(cell_difference)), shade=False,
        rcount=len(rows), ccount=len(heat_x), linewidth=0, zorder=2,
    )
    ax.plot_wireframe(
        x_mesh, t_mesh, numerical, **mesh_steps,
        color='#fff1ce', linewidth=1.65, alpha=.95, zorder=3,
    )
    ax.plot_wireframe(
        x_mesh, t_mesh, analytical, **mesh_steps,
        color=dashed_color, linewidth=1.2, linestyles=dashes, zorder=4,
    )
    ax.set(xlabel='x, м', ylabel='t, с', zlabel='u(x, t)')
    ax.set_xlim(heat_x[0], heat_x[-1])
    ax.set_ylim(times[0], times[-1])
    low, high = min(numerical.min(), analytical.min()), max(numerical.max(), analytical.max())
    margin = 0.045 * (high - low)
    ax.set_zlim(low - margin, high + margin)
    ax.xaxis.set_major_locator(FixedLocator([heat_x[0], (heat_x[0] + heat_x[-1])/2, heat_x[-1]]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.zaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_formatter(format_plot_tick)
        axis.set_pane_color((0.955, 0.965, 0.975, 1))
    ax.tick_params(labelsize=9.5, pad=2)
    ax.view_init(elev=27, azim=45)
    ax.set_box_aspect((1.05, 1.24, 0.78))
    bar = figure.colorbar(
        ScalarMappable(norm=color_scale, cmap=palette), ax=ax, shrink=0.68, pad=0.09,
        label='Абсолютная разность решений',
    )
    bar.ax.yaxis.set_major_formatter(format_plot_tick)
    figure.legend(
        handles=(
            Patch(facecolor=palette(0.56), edgecolor='#fff1ce', label='Численное решение'),
            Line2D([], [], color=dashed_color, linewidth=1.45, linestyle=dashes,
                   label='Аналитическое решение'),
        ),
        loc='outside upper center', ncols=2, frameon=False, handlelength=3.1,
        fontsize=10.5,
    )
    return figure


def solution_figures(x, fd, fe, reference, heat_x, layers, tau, heat_exact):
    """Построить три графика по уже рассчитанным значениям."""
    return (
        ode_comparison_figure(x, fd, fe, reference),
        heat_profile_figure(heat_x, layers, tau, heat_exact),
        heat_surface(heat_x, layers, tau, heat_exact),
    )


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

    print('\n' + title, rule, line(headers), rule, sep='\n')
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

    print('\nМКР использует разности второго порядка внутри и на краях.')
    print('МКЭ использует линейные элементы и двухточечную квадратуру Гаусса.')
    print('Обе системы решаются прогонкой. Эталон — степенной ряд до степени 46.')
    headers = ('i', 'x', 'a', 'b', 'c', 'd')
    for title, system, indices in (
        ('Таблица 1. Коэффициенты системы МКР после исключения', fd_system, range(len(x))),
        ('Таблица 2. Коэффициенты глобальной системы МКЭ', fe_system, range(len(x))),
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
    return x, fd, fe, reference


def heat_diagnostics(layers, fine, h, tau, reference):
    """Сравнить сетки в совпадающих узлах и вычислить ошибки относительно ряда."""
    common_error = max(abs(value - fine[2*j][2*i])
                       for j, layer in enumerate(layers) for i, value in enumerate(layer))
    common_final_error = max(abs(value - fine[-1][2*i])
                             for i, value in enumerate(layers[-1]))
    reference_error = max(abs(value - reference(i*h, j*tau))
                          for j, layer in enumerate(layers) for i, value in enumerate(layer))
    fine_error = max(abs(value - reference(i*h/2, 10)) for i, value in enumerate(fine[-1]))
    return common_error, common_final_error, reference_error, fine_error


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
    common, common_final, reference_error, fine_error = heat_diagnostics(layers, fine, h, tau, reference)
    coarse_error = max(abs(value - reference(i*h, 10)) for i, value in enumerate(layers[-1]))
    convergence = [(n, m, h, tau, coarse_error), (2*n, 2*m, h/2, tau/2, fine_error)]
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
    print(f'Максимальное межсеточное расхождение {number(common)}')
    print(f'Межсеточное расхождение при t = 10 с {number(common_final)}')
    print(f'Максимальное отклонение от аналитического ряда {number(reference_error)}')
    return x, layers, tau, reference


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

    figures = solution_figures(*ode_data, *heat_data)
    titles = ('Задание 1. Краевая задача', 'Задание 2. Профили', 'Задание 2. Сравнение в 3D')
    for figure, title in zip(figures, titles):
        figure.canvas.manager.set_window_title(f'Вариант 9. {title}')
    print('\nОткрываются три окна с графиками. Закройте их, чтобы завершить программу.', flush=True)
    plt.show()


if __name__ == '__main__':
    main()
