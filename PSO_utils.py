import random
from sumo_evaluator import *
import numpy as np

# Generate a random solution with M floats in the range [-1, 1]
def random_solution(M):
    sol = []
    for i in range(M):
      if i%2 == 0:
        sol.append(random.randint(min_interval, max_interval))
      else:
        sol.append(4)
    return np.array(sol)

def updateVelocity(particle, best, w, phi1, phi2):
    c1 = random.uniform(0, phi1)
    c2 = random.uniform(0, phi2)
    v = particle["velocity"]
    x = particle["string"]
    p = particle["pbest"]
    new_v = w*v + c1*np.random.random(size=len(x))*(p-x) + c2*np.random.random(size=len(x))*(best["string"]-x)
    #U = np.random.uniform(0, 1, len(new_v))
    # if U < 0.5, floor the velocity
    # if U >= 0.5, ceil the velocity
    #new_v = np.where(U < 0.5, np.floor(new_v), np.ceil(new_v))
    return new_v
        
def updatePosition(particle, v):
    x = particle["string"]
    new_x = x + v
    new_x = np.where(new_x < min_interval, min_interval, new_x)
    new_x = np.where(new_x > max_interval, max_interval, new_x)
    new_x[1::2] = 4
    U = np.random.uniform(0, 1, len(new_x))
    new_x = np.where(U < 0.5, np.floor(new_x), np.ceil(new_x))
    # modify type of new_x to int
    new_x = new_x.astype(int)
    return new_x

def updatePbest(particle):
    return particle

def evaluateAndUpdate(new_x, new_v, particle, evaluator, predicted):
    new_fitness = evaluator(new_x)
    sol = {
        "string": new_x,
        "velocity": new_v,
        "fitness": new_fitness,
        "pbest": new_x if new_fitness < particle["pbest_f"] else particle["pbest"],
        "pbest_f": new_fitness if new_fitness < particle["pbest_f"] else particle["pbest_f"],
        "prediction": predicted
    }
    return sol

# Generate N random solutions of M bits
def initialize(N, D):
    pop = [] 
    for i in range(N):
        sol ={
            "string": random_solution(D),
            "velocity": np.random.randint(min_interval, max_interval, size=D) / 2.0,
            "fitness": None,
            "pbest": None,
            "pbest_f": None,
            "prediction": None,
            }
        sol["fitness"] = None
        sol["pbest"] = sol["string"]
        sol["pbest_f"] = None
        pop.append(sol)
    return pop

# get best solution in the population
def best_solution(pop, include_predicted=False):
    # sort pop by fitness in ascending order, only if prediction is False
    if include_predicted:
        new_pop = sorted(pop, key = lambda i: i["fitness"], reverse=False)
    else:
        new_pop = sorted([s for s in pop if s["prediction"] != True], key = lambda i: i["fitness"], reverse=False) # sort the population
    if len(new_pop) == 0:
        return None
    return new_pop[0]

if __name__ == "__main__":
    from sumo_evaluator import *
    swarm = initialize(10, DIMENSION)
    for s in swarm:
        s["fitness"] = evaluate_solution(s["string"])
        s["pbest"] = s["string"]
        s["pbest_f"] = s["fitness"]
        s["prediction"] = False
        print(s["fitness"])
    for i in range(len(swarm)):
        new_v = updateVelocity(swarm[i], swarm[0], 0.5, 2.05, 2.05) 
        new_x = updatePosition(swarm[i], new_v)
        sol = evaluateAndUpdate(new_x, new_v, swarm[i], evaluate_solution, False)
        print(sol)
    print(best_solution(swarm))