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

from sumo_evaluator import *
from ANN_surrogate import *
from PSO_utils import *
from utils import *
from measurement import Measurement

# surrogate-assisted PSO
def SAPSO(cfg):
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
  swarm = initialize(init_pop_size, DIMENSION) # build the initial swarm and evaluate all solutions
  measure.end()
  measurement.update("initialization", measure)
  for s in swarm:
    measure.begin()
    s["fitness"] = evaluate_solution(s["string"])
    s["pbest"] = s["string"]
    s["pbest_f"] = s["fitness"]
    s["prediction"] = False
    #print(s["fitness"])
    measure.end()
    measurement.update("evaluation", measure)
    output_measurement(s, measure, cfg)
  FE = len(swarm)
  archive = swarm.copy()

  measure.begin()
  best_sol = best_solution(swarm)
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
    w = cfg["w_max"] - (cfg["w_max"] - cfg["w_min"]) * g / maxiter
    new_pop = []
    for i in range(len(swarm)):
      # update velocity
      measure.begin()
      new_v = updateVelocity(swarm[i], best_sol, w, cfg["phi1"], cfg["phi2"])
      new_x = updatePosition(swarm[i], new_v)
      measure.end()
      measurement.update("update", measure)
      if use_surrogate:
        measure.begin()
        sol = evaluateAndUpdate(new_x, new_v, swarm[i], predictor, True)
        measure.end()
        measurement.update("prediction", measure)
      else:
        measure.begin()
        sol = evaluateAndUpdate(new_x, new_v, swarm[i], evaluate_solution, False)
        if cfg["surrogate"]:
          archive.append(sol.copy())
        measure.end()
        measurement.update("evaluation", measure)
      output_measurement(sol, measure, cfg)
      new_pop.append(sol)
    # re-evaluate top 10 solutions
    if use_surrogate and cfg["retrain"]:
      measure.begin()
      sorted_idx = np.argsort([s["fitness"] for s in new_pop])
      measure.end()
      measurement.update("evaluation", measure)
      for i in range(10):
        measure.begin()
        new_pop[sorted_idx[i]] = evaluateAndUpdate(new_pop[sorted_idx[i]]["string"], new_pop[sorted_idx[i]]["velocity"], new_pop[sorted_idx[i]], evaluate_solution, False)
        archive.append(new_pop[sorted_idx[i]].copy())
        measure.end()
        measurement.update("evaluation", measure)
        output_measurement(new_pop[sorted_idx[i]], measure, cfg)
    measure.begin()
    swarm = new_pop
    
    # Get the best solution
    include_predicted = True if cfg["surrogate"] and not cfg["retrain"] else False
    best_sol_current = best_solution(swarm, include_predicted)
    updated = False
    if best_sol_current is not None and best_sol_current["fitness"] < best_sol["fitness"]:
        iter_best_sol = i
        best_sol = best_sol_current
        updated = True
    measure.end()
    measurement.update("update", measure)
    history[FE:(FE+len(swarm))] = best_sol["fitness"]
    FE = FE + len(swarm)
    if updated:
      output_best_history(FE, best_sol, measurement.measure_result, cfg)
    g = g + 1
    #print(best_sol)
  if use_surrogate and not cfg["retrain"]:
    # evaluate best solution with actual evaluation
    measure.begin()
    best_sol = evaluateAndUpdate(best_sol["string"], best_sol["velocity"], best_sol, evaluate_solution, False)
    measure.end()
    measurement.update("evaluation", measure)
    output_measurement(best_sol, measure, cfg)
  _, peak = tracemalloc.get_traced_memory()
  tracemalloc.stop()
  peak = peak / (1024 * 1024)
  return best_sol, iter_best_sol, history, measurement.measure_result, peak

if __name__ == "__main__":
  # arguments
  # command should be: python SAPSO.py config.cfg num_runs start_runs
  import sys
  if len(sys.argv) != 5:
    print("Usage: python SAPSO.py config.cfg instance num_runs start_runs")
    exit(1)
  # Algorithm configuration
  config_file = sys.argv[1]
  cfg = read_config(config_file)
  instance = sys.argv[2]
  cfg["dimension"] = get_dimension_from_instance(instance)
  cfg["result_dir"] = f"results_new_journal_{instance}"
  print(cfg)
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
    algo_name = ""
    if cfg["surrogate"]:
      algo_name += "sapso"
      if cfg["retrain"]:
        algo_name += "_retrain_" + str(cfg["num_initial_samples"])
      else:
        algo_name += "_pretrain_" + str(cfg["num_initial_samples"])
    else:
      algo_name += "pso_wo_surrogate"
    cfg["solution_file"] = f"all_solutions_{algo_name}_{cfg['run_id']}.csv"
    cfg["best_history_file"] = f"best_history_{algo_name}_{cfg['run_id']}.csv"
    sol, it, history, measure_result, peak = SAPSO(cfg)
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
