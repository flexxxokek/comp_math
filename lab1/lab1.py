import numpy as np
import matplotlib.pyplot as plt
import math

def calc_derivative_1(func: callable, point: float, step: float = 2 / (2**1.21)) -> float:
    return (func(point + step) - func(point)) / step

def calc_derivative_2(func: callable, point: float, step: float = 2 / (2**1.21)) -> float:
    return (func(point) - func(point - step)) / step

def calc_derivative_3(func: callable, point: float, step: float = 2 / (2**1.21)) -> float:
    return (func(point + step) - func(point - step)) / (2 * step)

def calc_derivative_4(func: callable, point: float, step: float = 2 / (2**1.21)) -> float:
    return      4 / 3 * (func(point + step) - func(point - step)) / (2 * step) -        \
                1 / 3 * (func(point + 2 * step) - func(point - 2 * step)) / (4 * step)  


def calc_derivative_5(func: callable, point: float, step: float = 2 / (2**1.21)) -> float:
    return      1.5 * (func(point + step) - func(point - step)) / (2 * step) -        \
                0.6 * (func(point + 2 * step) - func(point - 2 * step)) / (4 * step) +\
                0.1 * (func(point + 3 * step) - func(point - 3 * step)) / (6 * step)



def calc_all_derivatives(func: callable, *, point: float = 0) -> list:
    step_arr = []
    y1, y2, y3, y4, y5 = [], [], [], [], []

    


    for n in range(1, 22):
        step = 2 / 2 ** n
        step_arr.append(step)
        result = calc_derivative_1(func, point, step)
        y1.append(result)
        result = calc_derivative_2(func, point, step)
        y2.append(result)
        result = calc_derivative_3(func, point, step)
        y3.append(result)
        result = calc_derivative_4(func, point, step)
        y4.append(result)
        result = calc_derivative_5(func, point, step)
        y5.append(result)

    return [step_arr, y1, y2, y3, y4, y5]

def linear_regression(x, y):
    n = len(x)
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    
    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sum((x - x_mean) ** 2)
    
    if denominator == 0:
        return 0, y_mean
    
    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    
    return slope, intercept

def test_func(func: callable, derivative: callable, *, point: float = 0):
    results = calc_all_derivatives(func, point=point)
    step_arr = results[0]
    calc_y = results[1:]

    # print(calc_y[0])
    
    labels = ['Производная 1', 'Производная 2', 'Производная 3', 'Производная 4', 'Производная 5']
    
    real_y = derivative(point)

    
    for i, y in enumerate(calc_y):
        x_data = np.log(step_arr)
        error = np.abs(np.array(y) - real_y)
        for k, j in enumerate(error):
            if abs(j) < 1e-20:
                error[k] = 1e-20;
        y_data = np.log(error)

        slope, intercept = linear_regression(x_data, y_data)
        
        label = f'{labels[i]} (k={slope:.3f})'
        
        plt.plot(x_data, y_data, label=label, linewidth=2)
            
    plt.legend(fontsize=9)
    plt.xlabel('log(step)')
    plt.ylabel('log(error)')
    plt.title('Зависимость ошибки производных от шага')
    plt.grid(True, alpha=0.3)

def f1(x: float):
    return math.sin(x**2)

def f1_der(x: float):
    return math.cos(x**2) * 2 * x

def f2(x: float):
    return math.cos(math.sin(x))

def f2_der(x: float):
    return -math.sin(math.sin(x)) * math.cos(x)

def f3(x: float):
    return math.e ** (math.sin(math.cos(x)))

def f3_der(x: float):
    return math.e ** (math.sin(math.cos(x))) * math.cos(math.cos(x)) * -math.sin(x)

def f4(x: float):
    return math.log(x + 3)

def f4_der(x: float):
    return 1 / (x + 3)

def f5(x: float):
    return (x + 3) ** 0.5

def f5_der(x: float):
    return 0.5 * (x + 3) ** -0.5

test_func(f1, f1_der, point=0.1)

plt.show()
