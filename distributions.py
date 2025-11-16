import numpy as np

def theo_gaussian(x, mean, std):
    return (1/(std*np.sqrt(2*np.pi)))*np.exp(-0.5*((x-mean)/std)**2)

def theo_poisson(x, lamb):
    return (np.exp(-lamb) * lamb**x) / np.cumprod(np.where(x == 0, 1, x))

def theo_exponent(x, exp_constant, constant):
    return constant * np.exp(x / -exp_constant)

def gen_bernoulli(events, p, size):
    return np.random.binomial(n=events, p=p, size=size)

def gen_gaussian(mean, std, size):
    return np.random.normal(loc=mean, scale=std, size=size)

def gen_uniform(low, high, size):
    return np.random.uniform(low=low, high=high, size=size)
