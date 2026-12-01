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


def ode_comparison_figure(x, fd, fe, reference):
    """Показать решение в узлах и погрешность относительно степенного ряда."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    fd_color, fe_color, reference_color = '#ad4b2d', '#258294', '#15293d'
    figure, (values_ax, error_ax) = plt.subplots(
        ncols=2, figsize=(9.0, 3.8), layout='constrained',
        gridspec_kw={'width_ratios': (1.38, 1)},
    )

    (fd_line,) = values_ax.plot(
        x, fd, color=fd_color, linewidth=1.8, marker='o', markersize=4.2,
        label='Конечные разности',
    )
    (fe_line,) = values_ax.plot(
        x, fe, color=fe_color, linewidth=3.0, alpha=0.76, label='Конечные элементы',
    )
    # Пунктир оставляет видимой линию конечных элементов в местах совпадения.
    (reference_line,) = values_ax.plot(
        x, reference, color=reference_color, linestyle=(0, (3, 3)), linewidth=1.55,
        label='Степенной ряд',
    )
    values_ax.set(title='Решение в узлах сетки', xlabel='x', ylabel='y(x)')

    fd_error = [abs(computed - exact) for computed, exact in zip(fd, reference)]
    fe_error = [abs(computed - exact) for computed, exact in zip(fe, reference)]
    error_ax.plot(x, fd_error, color=fd_color, linewidth=1.8, marker='o', markersize=4.2)
    error_ax.plot(x, fe_error, color=fe_color, linewidth=1.8, marker='s', markersize=4.2)
    error_ax.set(
        title='Ошибка относительно ряда', xlabel='x',
        ylabel='Абсолютная погрешность', yscale='log',
    )

    tick_gap = (x[-1] - x[0]) / 3
    for ax in (values_ax, error_ax):
        ax.title.set_fontsize(14)
        ax.title.set_weight('semibold')
        ax.xaxis.label.set_size(12)
        ax.yaxis.label.set_size(12)
        ax.tick_params(labelsize=11, colors='#354755')
        ax.set_xlim(x[0] - 0.008, x[-1] + 0.008)
        ax.xaxis.set_major_locator(FixedLocator([x[0] + i*tick_gap for i in range(4)]))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='both', which='major', color='#d7dfe4', linewidth=0.74)
        ax.set_axisbelow(True)

    figure.legend(
        handles=(fd_line, fe_line, reference_line),
        loc='outside upper center', ncols=3, fontsize=11.5,
        frameon=False, handlelength=2.8,
    )
    return figure


def heat_profile_figure(heat_x, layers, tau, reference):
    """Сравнить численные и аналитические профили по одному моменту времени на панели."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

    numerical_color = '#71aeca'
    analytical_color = '#1c3e55'
    dash = (0, (4, 2.6))
    figure, axes = plt.subplots(2, 3, figsize=(7.1, 4.35), layout='constrained')

    def axis_label(value, _):
        return f'{value:g}'.replace('-', '−').replace('.', ',')

    for ax, seconds in zip(axes.flat, (0, 1, 2, 5, 10)):
        j = min(round(seconds / tau), len(layers) - 1)
        t = j * tau
        analytical = [reference(x, t) for x in heat_x]
        numerical = layers[j]
        max_error = max(abs(a - b) for a, b in zip(numerical, analytical))
        error_label = f'{max_error:.5f}'.replace('.', ',')

        ax.plot(heat_x, numerical, color=numerical_color, linewidth=3.0, zorder=3)
        ax.plot(heat_x, analytical, color=analytical_color, linestyle=dash, linewidth=1.35, zorder=4)
        panel_title = f't = {t:g} с'.replace('.', ',')
        note = 'Профили совпадают' if max_error == 0 else f'Макс. ошибка {error_label}'
        ax.set_title(f'{panel_title}\n{note}', fontsize=10, pad=5, linespacing=1.21)
        ax.set_xlim(heat_x[0], heat_x[-1])
        ax.margins(y=0.16)
        ax.xaxis.set_major_locator(FixedLocator([heat_x[0], (heat_x[0] + heat_x[-1]) / 2, heat_x[-1]]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.xaxis.set_major_formatter(FuncFormatter(axis_label))
        ax.yaxis.set_major_formatter(FuncFormatter(axis_label))
        ax.tick_params(labelsize=9, pad=2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(color='#d6dce2', linewidth=0.65)
        ax.set_axisbelow(True)

    legend_ax = axes[1, 2]
    legend_ax.set_axis_off()
    legend_ax.legend(
        handles=[
            Line2D([], [], color=numerical_color, linewidth=3.0, label='Численное решение'),
            Line2D([], [], color=analytical_color, linestyle=dash, linewidth=1.35, label='Аналитическое решение'),
        ],
        loc='center', handlelength=2.6, fontsize=9.0, frameon=False,
    )
    figure.supxlabel('x, м', fontsize=10)
    figure.supylabel('u(x, t)', fontsize=10)
    return figure


def heat_surface(heat_x, layers, tau, reference):
    """Показать численное и аналитическое решения рядом в одинаковом масштабе."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

    rows = np.linspace(0, len(layers) - 1, num=min(71, len(layers)), dtype=int)
    times = rows * tau
    x_mesh, t_mesh = np.meshgrid(heat_x, times)
    numerical = np.asarray([layers[j] for j in rows])
    analytical = np.asarray([[reference(x, t) for x in heat_x] for t in times])
    strides = {'rstride': max(1, (len(rows) - 1) // 10), 'cstride': max(1, (len(heat_x) - 1) // 8)}
    z_min = min(numerical.min(), analytical.min())
    z_max = max(numerical.max(), analytical.max())
    x_padding = (heat_x[-1] - heat_x[0]) * 0.05
    t_padding = (times[-1] - times[0]) * 0.05
    z_padding = (z_max - z_min) * 0.045

    figure, axes = plt.subplots(
        1, 2, figsize=(7.1, 3.65), layout='constrained',
        subplot_kw={'projection': '3d', 'computed_zorder': False},
    )
    figure.get_layout_engine().set(w_pad=0.1, wspace=0.06)
    figure.supylabel('u(x, t)', fontsize=10)
    numerical_ax, analytical_ax = axes
    numerical_ax.plot_surface(
        x_mesh, t_mesh, numerical, color='#8dbed8', alpha=0.45, shade=False,
        rcount=len(rows), ccount=len(heat_x), linewidth=0, zorder=2,
    )
    numerical_ax.plot_wireframe(
        x_mesh, t_mesh, numerical, **strides, color='#3a7f9e', linewidth=0.8, zorder=3,
    )
    analytical_ax.plot_wireframe(
        x_mesh, t_mesh, analytical, **strides, color='#1c3e55', linewidth=0.85,
        linestyles=(0, (3.3, 2.0)), zorder=3,
    )

    def axis_label(value, _):
        return f'{value:g}'.replace('-', '−').replace('.', ',')

    for ax, label in zip(axes, ('Численное решение', 'Аналитическое решение')):
        ax.set_title(label, fontsize=11, fontweight='bold', pad=7)
        ax.set_xlabel('x, м', fontsize=9, labelpad=0)
        ax.set_ylabel('t, с', fontsize=9, labelpad=0)
        ax.set_xlim(heat_x[0] - x_padding, heat_x[-1] + x_padding)
        ax.set_ylim(times[0] - t_padding, times[-1] + t_padding)
        ax.set_zlim(z_min - z_padding, z_max + z_padding)
        ax.xaxis.set_major_locator(FixedLocator([heat_x[0], (heat_x[0] + heat_x[-1]) / 2, heat_x[-1]]))
        ax.yaxis.set_major_locator(FixedLocator([times[0], (times[0] + times[-1]) / 2, times[-1]]))
        ax.zaxis.set_major_locator(MaxNLocator(nbins=4))
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_formatter(FuncFormatter(axis_label))
            axis.set_pane_color((0.955, 0.965, 0.975, 1))
        ax.tick_params(labelsize=9, pad=0)
        ax.view_init(elev=27, azim=45)
        ax.set_box_aspect((1.05, 1.24, 0.78))

    return figure


def ode_comparison_figure(x, fd, fe, reference):
    """Сравнить значения двух численных методов со степенным рядом."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

    figure, ax = plt.subplots(figsize=(8.8, 3.55), layout='constrained')
    ax.plot(
        x, fd, color='#ad4b2d', linewidth=2.1, marker='o', markersize=4.8,
        label='Метод конечных разностей', zorder=2,
    )
    ax.plot(
        x, fe, color='#69b0d7', linewidth=3.7,
        label='Метод конечных элементов', zorder=3,
    )
    # Тёмный пунктир поверх широкой линии МКЭ показывает совпадение в масштабе графика.
    ax.plot(
        x, reference, color='#15334d', linewidth=1.55,
        linestyle=(0, (3.4, 3.4)), label='Степенной ряд', zorder=4,
    )
    ax.set(title='Решение краевой задачи в узлах', xlabel='x', ylabel='y(x)')
    ax.title.set_fontsize(14)
    ax.title.set_weight('semibold')
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.tick_params(labelsize=11, colors='#354755')
    x_span = x[-1] - x[0]
    ax.set_xlim(x[0] - 0.02*x_span, x[-1] + 0.02*x_span)
    ax.xaxis.set_major_locator(FixedLocator([x[0] + i*x_span/3 for i in range(4)]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    decimal_comma = FuncFormatter(lambda value, _: f'{value:.2f}'.replace('.', ','))
    ax.xaxis.set_major_formatter(decimal_comma)
    ax.yaxis.set_major_formatter(decimal_comma)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color='#d7dfe4', linewidth=0.74)
    ax.legend(loc='upper left', frameon=False, handlelength=3.4, fontsize=11.2)
    return figure


def heat_profile_figure(heat_x, layers, tau, reference):
    """Сравнить численные и аналитические профили на одном графике."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    figure, ax = plt.subplots(figsize=(7.1, 4.35), layout='constrained')
    styles = (
        (0, '#9caebd', '#374c60', 'o'),
        (1, '#78bed9', '#075981', 's'),
        (2, '#c2a8e0', '#634096', '^'),
        (5, '#89c7aa', '#156847', 'D'),
        (10, '#eca18a', '#9d3525', 'v'),
    )
    dash = (0, (5, 4))
    time_handles = []
    plotted = set()
    marker_step = max(1, (len(heat_x) - 1) // 5)
    for profile, (seconds, light, dark, marker) in enumerate(styles):
        j = min(round(seconds / tau), len(layers) - 1)
        if j in plotted:
            continue
        plotted.add(j)
        t = j * tau
        analytical = [reference(x, t) for x in heat_x]
        ax.plot(heat_x, layers[j], color=light, linewidth=3.1, zorder=3)
        ax.plot(heat_x, analytical, color=dark, linewidth=1.5, linestyle=dash, zorder=4)
        ax.plot(
            heat_x, layers[j], color=dark, linestyle='none',
            marker=marker, markersize=4.2, markerfacecolor='white',
            markevery=(profile % marker_step, marker_step), zorder=5,
        )
        label = f'{t:g}'.replace('.', ',') + ' с'
        time_handles.append(Line2D(
            [], [], color=dark, marker=marker, markerfacecolor='white',
            markersize=4.5, linewidth=1.1, label=label,
        ))

    ax.set(title='Профили решения уравнения теплопроводности', xlabel='x, м', ylabel='u(x, t)')
    ax.title.set_weight('bold')
    ax.tick_params(labelsize=9.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(color='#d6dce2', linewidth=0.65)
    ax.set_axisbelow(True)

    def format_tick(value, _):
        return f'{value:g}'.replace('.', ',').replace('-', '−')

    ax.xaxis.set_major_formatter(FuncFormatter(format_tick))
    ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
    style_legend = ax.legend(
        handles=[
            Line2D([], [], color='#7a8d9f', linewidth=3.1, label='Численное решение'),
            Line2D([], [], color='#293541', linestyle=dash, linewidth=1.5, label='Аналитическое решение'),
        ],
        loc='lower left', frameon=False, handlelength=3.3, fontsize=9.5,
    )
    ax.add_artist(style_legend)
    ax.legend(
        handles=time_handles, loc='upper center', bbox_to_anchor=(0.5, -0.17),
        ncol=len(time_handles), frameon=False, fontsize=9.5, columnspacing=1.5,
    )
    return figure


def heat_surface(heat_x, layers, tau, reference):
    """Сравнить численную поверхность и аналитическую сетку на общих осях."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator

    # Для рисунка берём часть рассчитанных слоёв вместе с концами интервала.
    rows = np.linspace(0, len(layers) - 1, num=min(71, len(layers)), dtype=int)
    times = rows * tau
    x_mesh, t_mesh = np.meshgrid(heat_x, times)
    numerical = np.asarray([layers[j] for j in rows])
    analytical = np.asarray([[reference(x, t) for x in heat_x] for t in times])
    mesh_steps = {
        'rstride': max(1, (len(rows) - 1) // 10),
        'cstride': max(1, (len(heat_x) - 1) // 5),
    }

    solid_color, dashed_color = '#64a9c5', '#172d44'
    dashes = (0, (4.4, 3.2))
    figure = plt.figure(figsize=(7.1, 4.55), layout='constrained')
    ax = figure.add_subplot(projection='3d', computed_zorder=False)
    ax.plot_surface(
        x_mesh, t_mesh, numerical, color='#add7e5', shade=False, alpha=0.42,
        rcount=len(rows), ccount=len(heat_x), linewidth=0, zorder=2,
    )
    # Обе сетки рисуются в своих рассчитанных координатах на общих осях.
    # Широкая светлая линия видна в промежутках и по краям тёмного пунктира.
    ax.plot_wireframe(
        x_mesh, t_mesh, numerical, **mesh_steps,
        color=solid_color, linewidth=2.3, zorder=3,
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
    formatter = FuncFormatter(lambda value, _: f'{value:g}'.replace('-', '−').replace('.', ','))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_formatter(formatter)
        axis.set_pane_color((0.955, 0.965, 0.975, 1))
    ax.tick_params(labelsize=9.5, pad=2)
    ax.view_init(elev=27, azim=45)
    ax.set_box_aspect((1.05, 1.24, 0.78))
    figure.legend(
        handles=(
            Line2D([], [], color=solid_color, linewidth=2.8, label='Численное решение'),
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
