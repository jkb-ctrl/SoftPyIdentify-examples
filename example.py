'''
The example for softpyidenitfy.

Two parts:
a) generate data -> creates data to identify object
b) identify -> example of identification 

'''
import softpyidentify as spt

import numpy as np
import matplotlib.pyplot as plt
import control as ct

'''
Part a) generate data
'''

def generate_input(period):
    t = np.arange(0.0, 240.0, 0.001)
    N = len(t)

    u = np.zeros(N)
    
    t_s = period
    t_e = t_s + period

    while t_e < t[-1]:
        i_s = np.argmin(np.abs(t - t_s))
        i_e = np.argmin(np.abs(t - t_e))
        u[i_s:i_e] = np.random.uniform(low=-1.0, high=1.0)
        
        t_s = t_s + period
        t_e = t_e + period
        
    return t, u

def create_dynamic_system(s0, alpha, omega, k):
    z0 = s0/k
    s = ct.tf('s')
    Gfast = k*(alpha**2 + omega**2)/(s*s + 2*alpha*s + alpha**2 + omega**2)
    Gslow = (s+z0)/(s+s0)
    return Gfast*Gslow

def example_data():
    # generate input
    period = 20.0
    t, u = generate_input(period)
    # initial nonlinear dynamics: 2x^3 + x + 10
    p_nlr = np.poly1d([2.0, 0.0, 1.0, 10.0])
    v = p_nlr(u)
    # create dynamic system
    Gsys = create_dynamic_system(1.0/4.0, 1.0/0.2, 10.0, 0.6)
    print(Gsys)
    # calculate output response:
    r = ct.forced_response(Gsys, t, v)
    y = np.array(r.outputs)
    # chosen based on the observation of plots
    duration_fast = 1.0
    # return data
    return t, u, y, period, duration_fast

'''
Part b) identification
'''

t, u, y, period, duration_fast = example_data()

# split signal
steps = spt.split_signal(t, u, y, period, duration_fast=duration_fast)

for step in steps:
    # input - output (total) for each step
    ax = plt.subplot(111)    
    ax.plot(step.t, step.u, label='input')
    ax.plot(step.t, step.y, label='output')
    plt.xlabel('time')
    plt.ylabel('input u, output y')
    plt.legend()
    plt.tight_layout()
    plt.savefig("step-all-{0}.jpg".format(step.idx))
    plt.close()
    
    # input - output (only fast part) for each step
    ax = plt.subplot(111)    
    ax.plot(step.get_fast().t, step.get_fast().u, label='input')
    ax.plot(step.get_fast().t, step.get_fast().y, label='output')
    plt.xlabel('time')
    plt.ylabel('input u, output y')
    plt.legend()
    plt.tight_layout()
    plt.savefig("step-fast-{0}.jpg".format(step.idx))
    plt.close()

# identification of static nonlinear model
static_model, poly_static_model, u_static, y_static, y_static_model = spt.identify_static(steps)
print("static model: {0}".format(static_model))

ax = plt.subplot(111)    
ax.plot(u_static, y_static, label='static', linestyle='None', marker='x')
ax.plot(u_static, y_static_model, label='model', linestyle='None', marker='o')
plt.xlabel('input u')
plt.ylabel('output y')
plt.legend()
plt.tight_layout()
plt.savefig("static.jpg")
plt.close()

# identification of fast dynamics    
k_fast, alpha, omega = spt.identify_fast(steps, static_model)
print("k_fast={0}, alpha={1}, omega={2}".format(k_fast, alpha, omega))

for step in steps:
    y_model = spt.get_fast_model_y(step, poly_static_model, k_fast, alpha, omega)
    ax = plt.subplot(111)    
    ax.plot(step.t[0:step.i_fast], step.y[0:step.i_fast], label='data')
    ax.plot(step.get_fast().t, y_model, label='model')
    plt.xlabel('time')
    plt.ylabel('output y')
    plt.legend()
    plt.tight_layout()
    plt.savefig("step-model-fast-compare-{0}.jpg".format(step.idx))
    plt.close()


# identification of slow dynamics
s0, z0 = spt.identify_slow(steps, static_model, k_fast = k_fast)
print("s0={0}, z0={1}".format(s0, z0))

for step in steps:
    y_model = spt.get_slow_model_y(step, s0, z0, poly_static_model, k_fast = k_fast)
    ax = plt.subplot(111)    
    ax.plot(step.t, step.y, label='data')
    ax.plot(step.get_after().t, y_model, label='model')
    plt.xlabel('time')
    plt.ylabel('output y')
    plt.legend()
    plt.tight_layout()
    plt.savefig("step-model-slow-compare-{0}.jpg".format(step.idx))
    plt.close()
