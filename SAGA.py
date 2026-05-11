import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from keras.models import Sequential
from keras.layers import Dense
import subprocess
import os
import shutil
import functools

#from google.colab import drive
import math
import random
import matplotlib.pyplot as plt
from functools import partial

import pyRAPL
pyRAPL.setup(devices=None, socket_ids=None)
csv_output = pyRAPL.outputs.CSVOutput('measurement.csv')
import tracemalloc

from PSO_utils import *
from sumo_evaluator import *
from ANN_surrogate import *
from utils import *
from measurement import Measurement

def polynomial_mutation(individual, mutation_prob, distribution_index, min_value, max_value):
    """
    Perform polynomial mutation on the population.

    Args:
    - population: List of individuals (each individual represented as a list of real-valued parameters).
    - mutation_prob: Probability of mutation for each parameter.
    - distribution_index: Distribution index parameter (usually denoted as eta).
    - min_value: Minimum value allowed for a parameter.
    - max_value: Maximum value allowed for a parameter.

    Returns:
    - mutated_population: Mutated population.
    """
    mutated_individual = [v for v in individual]
    for i in range(len(individual)//2):
      j = i * 2
      param = individual[j]
      if np.random.rand() <= mutation_prob:
        u = np.random.rand()
        if u <= 0.5:
            delta = (2 * u) ** (1 / (distribution_index + 1)) - 1
        else:
            delta = 1 - (2 * (1 - u)) ** (1 / (distribution_index + 1))
        mutated_param = param + delta * (max_value - min_value)
        mutated_param = max(min(mutated_param, max_value), min_value)  # Ensure param remains within bounds
        if mutated_param < 4:  mutated_param = 4
        if mutated_param > 60: mutated_param = 60
        mutated_individual[j] = int(mutated_param)
    return mutated_individual

def mutate(s, distribution_index):
  s = polynomial_mutation(s, 1.0 / len(s), distribution_index, 4, 60)

def uniform_crossover(p1, p2):
  # uniform crossover
  c1 = p1.copy()
  c2 = p2.copy()
  for i in range(len(p1)):
    if random.random() < 0.5:
      c1[i] = p2[i]
      c2[i] = p1[i]
  return c1, c2

"""
def rank_selection(pop, rank):
  r = random.random() * (len(pop) * (len(pop) + 1)) / 2
  s = 0
  for i in range(len(pop)):
    s += len(pop) - i
    if s >= r:
      p1 = pop[rank[i]]
      break
  r = random.random() * (len(pop) * (len(pop) + 1)) / 2
  s = 0
  for i in range(len(pop)):
    s += len(pop) - i
    if s >= r:
      p2 = pop[rank[i]]
      break
  return p1, p2
"""

def evaluate(new_x, evaluator, predicted):
    new_fitness = evaluator(new_x)
    sol = {
        "string": new_x,
        "fitness": new_fitness,
        "prediction": predicted
    }
    return sol
def tournament_selection(pop):
  ps = []
  for i in range(2):
    r1, r2 = np.random.choice(len(pop), 2, replace=False)
    if pop[r1]["fitness"] < pop[r2]["fitness"]:
      ps.append(pop[r1])
    else:
      ps.append(pop[r2])
  return ps[0], ps[1]

# Generate N random solutions of M bits
def initializeGA(N, D):
    pop = [] 
    for i in range(N):
        sol ={
            "string": random_solution(D),
            "fitness": None,
            "prediction": None,
            }
        sol["fitness"] = None
        pop.append(sol)
    return pop
# surrogate-assisted GA 
def SAGA(cfg):
  # initial seed for replicability
  random.seed(int(cfg["seed"]))
  tf.random.set_seed(int(cfg["tf_seed"]))
  np.random.seed(int(cfg["np_seed"]))

  DIMENSION = cfg["dimension"] 
  evaluate_solution = cfg["eval_func"]
  measure = pyRAPL.Measurement("measurement")
  measurement = Measurement()

  init_output_files(cfg)
  tracemalloc.start()
  # Initial steps
  #init_pop_size = cfg["num_initial_samples"] if cfg["surrogate"] else cfg["pop_size"]
  init_pop_size = cfg["pop_size"]
  measure.begin()
  population = initializeGA(init_pop_size, DIMENSION) # build the initial population and evaluate all solutions
  measure.end()
  measurement.update("initialization", measure)
  for s in population:
    measure.begin()
    s["fitness"] = evaluate_solution(s["string"])
    s["prediction"] = False
    #print(s["fitness"])
    measure.end()
    measurement.update("evaluation", measure)
    output_measurement(s, measure, cfg)
  FE = len(population)
  archive = population.copy()

  measure.begin()
  best_sol = best_solution(population)
  measure.end()
  measurement.update("initialization", measure)
  iter_best_sol = 0
  # Evolutive steps
  g = 0
  history = np.zeros(int(cfg["maxfe"]))
  history[:FE] = best_sol["fitness"]
  output_best_history(FE, best_sol, measurement.measure_result, cfg)
  maxiter = cfg["maxfe"] // cfg["pop_size"]
  use_surrogate = False
  trained = False
  while FE < cfg["maxfe"]:
    if cfg["surrogate"] and len(archive) >= cfg["num_initial_samples"]:
      use_surrogate = True

    # retrain ann
    if use_surrogate and (not trained or cfg["retrain"]):
      measure.begin()
      model = ANN_training(archive)
      predictor = partial(predict_solution, model)
      measure.end()
      measurement.update("training", measure)
      trained = True
    new_pop = []
    sorted_idx = np.argsort([s["fitness"] for s in population])
    for i in range(len(population)//2):
      # update velocity
      measure.begin()
      #parent1, parent2 = rank_selection(population, sorted_idx)
      parent1, parent2 = tournament_selection(population)
      off1, off2 = uniform_crossover(parent1["string"], parent2["string"])
      mutate(off1, cfg["distributed_index"])
      mutate(off2, cfg["distributed_index"])
      measure.end()
      measurement.update("update", measure)
      if use_surrogate:
        measure.begin()
        f1 = predictor(off1)
        off1 = {"string": off1, "fitness": f1, "prediction": True}
        f2 = predictor(off2)
        off2 = {"string": off2, "fitness": f2, "prediction": True}
        measure.end()
        measurement.update("prediction", measure)
      else:
        measure.begin()
        f1 = evaluate_solution(off1)
        print(f1)
        off1 = {"string": off1, "fitness": f1, "prediction": False}
        f2 = evaluate_solution(off2)
        print(f2)
        off2 = {"string": off2, "fitness": f2, "prediction": False}
        if cfg["surrogate"]:
          archive.append(off1.copy())
          archive.append(off2.copy())
        measure.end()
        measurement.update("evaluation", measure)
      output_measurement(off1, measure, cfg)
      output_measurement(off2, measure, cfg)
      new_pop.append(off1)
      new_pop.append(off2)
    # re-evaluate top 10 solutions
    if use_surrogate and cfg["retrain"]:
      measure.begin()
      sorted_idx = np.argsort([s["fitness"] for s in new_pop])
      measure.end()
      measurement.update("evaluation", measure)
      for i in range(10):
        measure.begin()
        new_pop[sorted_idx[i]] = evaluate(new_pop[sorted_idx[i]]["string"], evaluate_solution, False)
        archive.append(new_pop[sorted_idx[i]].copy())
        measure.end()
        measurement.update("evaluation", measure)
        output_measurement(new_pop[sorted_idx[i]], measure, cfg)
    measure.begin()
    new_pop.extend(population)
    new_pop = sorted(new_pop, key = lambda i: i["fitness"], reverse=False)
    population = new_pop[:len(population)]
    # remain top two from the population
    #population = sorted(population, key = lambda i: i["fitness"], reverse=False)
    #new_pop.extend(population[:2])
    #new_pop = sorted(new_pop, key = lambda i: i["fitness"], reverse=False)
    #population = new_pop[:len(population)]
    
    # Get the best solution
    include_predicted = True if cfg["surrogate"] and not cfg["retrain"] else False
    best_sol_current = best_solution(population, include_predicted)
    updated = False
    if best_sol_current is not None and best_sol_current["fitness"] < best_sol["fitness"]:
        iter_best_sol = i
        best_sol = best_sol_current
        updated = True
    measure.end()
    measurement.update("update", measure)
    history[FE:(FE+len(population))] = best_sol["fitness"]
    FE = FE + len(population)
    if updated:
      output_best_history(FE, best_sol, measurement.measure_result, cfg)
    g = g + 1
    #print(best_sol)
  if use_surrogate and not cfg["retrain"]:
    # evaluate best solution with actual evaluation
    measure.begin()
    best_sol = evaluate(best_sol["string"], evaluate_solution, False)
    measure.end()
    measurement.update("evaluation", measure)
    output_measurement(best_sol, measure, cfg)
  _, peak = tracemalloc.get_traced_memory()
  tracemalloc.stop()
  peak = peak / (1024 * 1024)
  return best_sol, iter_best_sol, history, measurement.measure_result, peak

if __name__ == "__main__":
  # arguments
  # command should be: python SAGA.py config.cfg num_runs start_runs
  import sys
  if len(sys.argv) != 5:
    print("Usage: python SAGA.py config.cfg instance num_runs start_runs")
    exit(1)
  # Algorithm configuration
  config_file = sys.argv[1]
  cfg = read_config(config_file)
  instance = sys.argv[2]
  #cfg["dimension"] = DIMENSION
  cfg["dimension"] = get_dimension_from_instance(instance) 
  cfg["result_dir"] = f"results_new_journal_{instance}"
  num_runs = int(sys.argv[3])
  start_runs = int(sys.argv[4])
  seeds = np.loadtxt("0.txt", dtype=int)[start_runs:num_runs]
  tf_seeds = np.loadtxt("1.txt", dtype=int)[start_runs:num_runs]
  np_seeds = np.loadtxt("2.txt", dtype=int)[start_runs:num_runs]
  fit = 0
  cfg["eval_func"] = functools.partial(evaluate_solution, instance=instance)
  #cfg["eval_func"] = test_evaluation
  if not os.path.exists(cfg["result_dir"]):
    # create result directory
    os.makedirs(cfg["result_dir"])
  for i in range(num_runs-start_runs):
    print("Run:", i)
    cfg["seed"] = seeds[i]
    cfg["tf_seed"] = tf_seeds[i]
    cfg["np_seed"] = np_seeds[i]
    cfg["run_id"] = start_runs + i
    print(cfg)
    algo_name = ""
    if cfg["surrogate"]:
      algo_name += "saga"
      if cfg["retrain"]:
        algo_name += "_retrain_" + str(cfg["num_initial_samples"])
      else:
        algo_name += "_pretrain_" + str(cfg["num_initial_samples"])
    else:
      algo_name += "ga_wo_surrogate"
    if os.path.exists(os.path.join(cfg["result_dir"], f"measure_result_{algo_name}_{cfg['run_id']}.txt")):
      print("Already exists")
      exit(0)
    cfg["solution_file"] = f"all_solutions_{algo_name}_{cfg['run_id']}.csv"
    cfg["best_history_file"] = f"best_history_{algo_name}_{cfg['run_id']}.csv"
    sol, it, history, measure_result, peak = SAGA(cfg)
    prefix = "s" if cfg["surrogate"] else "ns"
    with open(os.path.join(cfg["result_dir"], f"measure_result_{algo_name}_{cfg['run_id']}.txt"), "w") as fw:
      for key, value in measure_result.items():
        fw.write(f"{key}: {value}\n")
      fw.write(f"memory: {peak}\n")
    # plot history with matplotlib and save it as a png file
    prefix = "s" if cfg["surrogate"] else "ns"
    np.savetxt(os.path.join(cfg["result_dir"], f'history_{algo_name}_{cfg["run_id"]}.csv'), history, delimiter=',')
    plt.plot(history)
    plt.xlabel('FEs')
    plt.ylabel('Fitness')
    plt.savefig(os.path.join(cfg["result_dir"], f'history_{algo_name}_{cfg["run_id"]}.pdf'))
    plt.close()

    fit += sol["fitness"]
    csv_output.save()
  #print("PSO average fitness:", fit/len(seeds))
