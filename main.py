import ast
import json
import sys
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded

FUNCTIONS = {name: getattr(math, name) for name in (
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh',
    'exp', 'log', 'log10', 'sqrt', 'fabs', 'floor', 'ceil')}
FUNCTIONS.update(abs=abs, ln=math.log, tg=math.tan, ctg=lambda x: 1/math.tan(x),
                 cot=lambda x: 1/math.tan(x), arctg=math.atan)
CONSTANTS = {'pi': math.pi, 'e': math.e}


def expression(value, variables=()):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f'Некорректное выражение: {value!r}')
    source = str(value).replace('^', '**')
    tree = ast.parse(source, mode='eval')
    def check(node):
        if isinstance(node, ast.Expression):
            check(node.body)
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return
        elif isinstance(node, ast.Name) and node.id in (*variables, *CONSTANTS):
            return
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            check(node.left); check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            check(node.operand)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
            for arg in node.args:
                check(arg)
        else:
            raise ValueError(f'Недопустимый элемент в {source!r}: {ast.dump(node)}')
    check(tree)
    code = compile(tree, '<формула>', 'eval')
    def calculate(*args):
        env = {**FUNCTIONS, **CONSTANTS, **dict(zip(variables, map(float, args)))}
        try:
            value = float(eval(code, {'__builtins__': {}}, env))
        except (ArithmeticError, ValueError, TypeError) as exc:
            raise ValueError(f'Не удалось вычислить {source!r} при {dict(zip(variables, args))}: {exc}') from exc
        if not math.isfinite(value):
            raise ValueError(f'Nan или беск значение формулы {source!r}')
        return value
    return calculate


def number(value):
    return expression(value)()


def read_input(path):
    with Path(path).open(encoding='utf-8-sig') as file:
        return json.load(file)


def grid_pair(a, b, requested_h, min_steps):
    if not b > a or not requested_h > 0:
        raise ValueError('Требуется a < b и h > 0.')
    ratio = (b-a)/requested_h
    nearest = round(ratio)
    n = nearest if math.isclose(ratio, nearest, rel_tol=1e-12, abs_tol=1e-12) else math.ceil(ratio)
    n = max(min_steps, n)
    coarse, fine = np.linspace(a, b, n+1), np.linspace(a, b, 2*n+1)
    if np.any(np.diff(fine) <= 0):
        raise ValueError('Шаг слишком мал для точности float64.')
    return coarse, fine


def rk4_step(rhs, x, u, h):
    k1 = rhs(x, u)
    k2 = rhs(x+h/2, u+h*k1/2)
    k3 = rhs(x+h/2, u+h*k2/2)
    k4 = rhs(x+h, u+h*k3)
    return u+h*(k1+2*k2+2*k3+k4)/6


def integrate(rhs, x, initial, method):
    h = (x[-1]-x[0])/(len(x)-1)
    u = np.empty((len(x), len(initial)), dtype=float)
    u[0] = initial
    if method not in ('euler', 'rk4', 'adams'):
        raise ValueError(f'Неизвестный метод {method}')
    if method == 'adams' and len(x) < 4:
        raise ValueError('Для Адамса нужны как минимум четыре начальные точки.')
    for i in range(len(x)-1):
        if method == 'euler':
            u[i+1] = u[i]+h*rhs(x[i], u[i])
        elif method == 'rk4' or i < 3:
            u[i+1] = rk4_step(rhs, x[i], u[i], h)
        else:
            f0, f1, f2, f3 = (rhs(x[j], u[j]) for j in (i, i-1, i-2, i-3))
            u[i+1] = u[i]+h*(55*f0-59*f1+37*f2-9*f3)/24
        if not np.all(np.isfinite(u[i+1])):
            raise ValueError(f'Численное решение перестало быть конечным при x={x[i+1]}.')
    return u


def exact_values(formula, x):
    f = expression(formula, ('x',))
    return np.array([f(t) for t in x])


def reference_derivative(formula, x, a, b):
    f = expression(formula, ('x',))
    step = min((b-a)/8, 1e-4*max(1, abs(x)))
    s = step if x == a else -step
    return (-25*f(x)+48*f(x+s)-36*f(x+2*s)+16*f(x+3*s)-3*f(x+4*s))/(12*s)


def check_reference(label, actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-5):
        print(f'!!!точная формула не согласуется с {label}: {actual:.9g} != {expected:.9g}. Проверьте входные данные.')


def report(x, fine_x, exact, fine_exact, results, task):
    print(f'Шаг h = {(x[-1]-x[0])/(len(x)-1):.10g}; h/2 = {(fine_x[-1]-fine_x[0])/(len(fine_x)-1):.10g}')
    print(f'Узлов: {len(x)} и {len(fine_x)}. Оценка Рунге–Ромберга относится к мелкой сетке в общих узлах.')
    fig, (ax, ae) = plt.subplots(1, 2, figsize=(13, 5), layout='constrained')
    fig.suptitle(f'Задание {task}')
    ax.plot(fine_x, fine_exact, 'k-', linewidth=2, label='Точное решение')
    maxima = []
    for idx, (name, p, y, yf) in enumerate(results, start=1):
        yf_common = yf[::2]
        err = np.abs(y-exact)
        errf = np.abs(yf_common-exact)
        rr = np.abs(yf_common-y)/(2**p-1)
        table = np.column_stack((x, exact, y, yf_common, err, errf, rr))
        print(f'\n{name}, порядок p = {p}')
        headers = ['x', 'y_exact', 'y_h', 'y_h/2', '|e_h|', '|e_h/2|', 'Рунге–Ромберг']
        print(' '.join(f'{v:>14}' for v in headers))
        for row in table:
            print(' '.join(f'{v:14.7e}' for v in row))
        coarse_max = float(err.max())
        fine_max = float(np.max(np.abs(yf-fine_exact)))
        rr_max = float(rr.max())
        maxima.append((name, p, coarse_max, fine_max, rr_max))
        print(f'Макс. фактическая ошибка h: {coarse_max:.8e}')
        print(f'Макс. фактическая ошибка h/2 (все узлы): {fine_max:.8e}')
        print(f'Макс. оценка Рунге–Ромберга h/2 (общие узлы): {rr_max:.8e}')
        line, = ax.plot(x, y, 'o--', markersize=3, label=f'{name}, h')
        ae.plot(x, errf, '-', color=line.get_color(), label=f'{name}: точная ошибка h/2')
        ae.plot(x, rr, '--', color=line.get_color(), label=f'{name}: Рунге–Ромберг h/2')
    ax.set(title='Численные и точное решения', xlabel='x', ylabel='y(x)')
    ae.set(title='Абсолютные погрешности в общих узлах', xlabel='x', ylabel='Абсолютная погрешность')
    ae.set_yscale('symlog', linthresh=1e-12)
    ae.set_ylim(bottom=0)
    for axis in (ax, ae):
        axis.grid(True, alpha=.3)
        axis.legend(fontsize=8)
    return maxima


def solve_4_1(data):
    a, b, h = (number(data[k]) for k in ('a', 'b', 'h'))
    initial = np.array([number(data['y0']), number(data['z0'])])
    f = expression(data['f'], ('x', 'y', 'z'))
    def rhs(x, u):
        y, z = u
        return np.array([z, f(x, y, z)])
    x, fine_x = grid_pair(a, b, h, min_steps=4)
    exact, fine_exact = (exact_values(data['exact'], mesh) for mesh in (x, fine_x))
    check_reference('y(a)', exact[0], initial[0])
    check_reference("y'(a)", reference_derivative(data['exact'], a, a, b), initial[1])
    print(f"4.1. {data.get('title', '')}\ny'' = {data['f']}\nЗапрошенный шаг: {h:g}")
    results = []
    for key, name, p in [('euler', 'Метод Эйлера', 1), ('rk4', 'Рунге–Кутта 4', 4), ('adams', 'Адамс–Башфорт 4', 4)]:
        y = integrate(rhs, x, initial, key)[:, 0]
        yf = integrate(rhs, fine_x, initial, key)[:, 0]
        results.append((name, p, y, yf))
    return report(x, fine_x, exact, fine_exact, results, '4.1')



def boundary(data):
    alpha, beta, gamma = (number(data[k]) for k in ('alpha', 'beta', 'gamma'))
    scale = math.hypot(alpha, beta)
    if scale == 0:
        raise ValueError('alpha и beta не могут одновременно равняться нулю.')
    return np.array([alpha, beta])/scale, gamma/scale


def coefficients(data):
    A, B, C, D = (expression(data[k], ('x',)) for k in ('A', 'B', 'C', 'D'))
    def normalized(x):
        leading = A(x)
        if leading == 0:
            raise ValueError(f'A(x)=0 при x={x:g}. Стандартная стрельба требует регулярного ОДУ на всём отрезке; необходим специальный метод для особой точки.')
        return B(x)/leading, C(x)/leading, D(x)/leading
    return normalized


def shooting(x, coeff, left, right):
    l, gl = left; r, gr = right
    initial = [*(gl*l), -l[1], l[0]]
    def rhs(t, state):
        p, q, f = coeff(t)
        u, du, v, dv = state
        return np.array([du, f-p*du-q*u, dv, -p*dv-q*v])
    uv = integrate(rhs, x, initial, 'rk4')
    u, v = uv[:, :2], uv[:, 2:]
    response = float(r @ v[-1])
    if abs(response) <= 100*np.finfo(float).eps*max(1, np.linalg.norm(v[-1])):
        raise ValueError('Стрельба: краевые условия вырождены или плохо обусловлены.')
    t = (gr-r@u[-1])/response
    solution = u+t*v
    if not np.all(np.isfinite(solution)):
        raise ValueError('Стрельба: решение не является конечным.')
    return solution[:, 0]


def finite_difference(x, coeff, left, right):
    n = len(x)-1
    if n < 2:
        raise ValueError('Конечным разностям нужны минимум три узла.')
    h = (x[-1]-x[0])/n
    band = np.zeros((5, n+1))
    rhs = np.zeros(n+1)
    def put(i, j, value):
        band[2+i-j, j] = value
    (a, b), g = left
    put(0, 0, a-3*b/(2*h)); put(0, 1, 2*b/h); put(0, 2, -b/(2*h)); rhs[0] = g
    for i in range(1, n):
        p, q, f = coeff(x[i])
        put(i, i-1, 1-p*h/2); put(i, i, -2+q*h*h); put(i, i+1, 1+p*h/2)
        rhs[i] = f*h*h
    (a, b), g = right
    put(n, n-2, b/(2*h)); put(n, n-1, -2*b/h); put(n, n, a+3*b/(2*h)); rhs[n] = g
    try:
        return solve_banded((2, 2), band, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Конечные разности: матрица системы вырождена.') from exc


def solve_4_2(data):
    a, b, h = (number(data[k]) for k in ('a', 'b', 'h'))
    x, fine_x = grid_pair(a, b, h, min_steps=2)
    left, right = boundary(data['left']), boundary(data['right'])
    coeff = coefficients(data)
    for t in fine_x:
        coeff(t)
    for t in (fine_x[:-1]+fine_x[1:])/2:
        coeff(t)
    exact, fine_exact = (exact_values(data['exact'], mesh) for mesh in (x, fine_x))
    for t, y, (row, gamma), label in [(a, exact[0], left, 'левым условием'), (b, exact[-1], right, 'правым условием')]:
        z = reference_derivative(data['exact'], t, a, b) if row[1] else 0
        check_reference(label, row @ [y, z], gamma)
    print(f"4.2. {data.get('title', '')}\nA(x)y'' + B(x)y' + C(x)y = D(x)\nЗапрошенный шаг: {h:g}")
    print(f'Размеры конечно-разностной системы: {len(x)}×{len(x)} и {len(fine_x)}×{len(fine_x)}')
    results = []
    for method, name, p in [(shooting, 'Метод стрельбы (РК4)', 4), (finite_difference, 'Конечно-разностный метод', 2)]:
        results.append((name, p, method(x, coeff, left, right), method(fine_x, coeff, left, right)))
    return report(x, fine_x, exact, fine_exact, results, '4.2')



def main():
    folder = Path(__file__).resolve().parent
    for filename, solver in [('input_4_1.json', solve_4_1),
                             ('input_4_2.json', solve_4_2)]:
        try:
            solver(read_input(folder / filename))
        except (ValueError, KeyError, OSError, SyntaxError, TypeError, ArithmeticError) as exc:
            sys.exit(f'Ошибка входных данных или вычислений ({filename}): {exc}')
    plt.show()


if __name__ == '__main__':
    main()
