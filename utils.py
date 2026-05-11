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

#from google.colab import drive
import math
import random
import matplotlib.pyplot as plt
from functools import partial
from ANN_surrogate import *
from measurement import Measurement

def test_evaluation(s):
  # rastrigin function
  # f(x) = 10n + sum(x_i^2 - 10cos(2pi*x_i))
  return 10*len(s) + sum([x**2 - 10*math.cos(2*math.pi*x) for x in s])

def predict_solution(model, s):
  new_sol = np.reshape(s, (1, -1))
  return get_prediction(model, new_sol)

def init_output_files(cfg):
  result_dir = cfg["result_dir"]
  file_name = cfg["solution_file"]
  with open(os.path.join(result_dir, file_name), "w") as fw:
    fw.write("fitness,prediction,pkg,dram,duration")
    for i in range(cfg["dimension"]):
      fw.write(f",v{i}")
    fw.write("\n")
  file_name = cfg["best_history_file"]
  tmp_measurement = Measurement()
  with open(os.path.join(result_dir, file_name), "w") as fw:
    fw.write("FE,best_fitness,predicted")
    for key, value in tmp_measurement.measure_result.items():
      for k, v in value.items():
        fw.write(f",{key}_{k}")
    for i in range(cfg["dimension"]):
      fw.write(f",v{i}")
    fw.write("\n")

def output_measurement(sol, measure, cfg):
  result_dir = cfg["result_dir"]
  file_name = cfg["solution_file"]
  with open(os.path.join(result_dir, file_name), "a") as fw:
    fw.write(f"{sol['fitness']},{sol['prediction']}")
    fw.write(f",{measure.result.pkg[0] if measure.result.pkg is not None else 0}")
    fw.write(f",{measure.result.dram[0] if measure.result.dram is not None else 0}")
    fw.write(f",{measure.result.duration if measure.result.duration is not None else 0}")
    for s in sol["string"]:
      fw.write(f",{s}")
    fw.write("\n")

def output_best_history(FE, best_sol, measure_result, cfg):
  result_dir = cfg["result_dir"]
  file_name = cfg["best_history_file"]
  with open(os.path.join(result_dir, file_name), "a") as fw:
    fw.write(f"{FE},{best_sol['fitness']}," + str(best_sol["prediction"]).lower())
    for key, value in measure_result.items():
      for k, v in value.items():
        fw.write(f",{v}")
    for s in best_sol["string"]:
      fw.write(f",{s}")
    fw.write("\n")

def is_int(value):
    try:
        int(value)
        return True
    except ValueError:
        return False

def is_float(value):
    try:
        float(value)
        return True
    except ValueError:
        return False
        
def read_config(file_path):
    config_dict = {}
    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if line:
                key, value = line.split(':', 1)
                key = key.strip()
                value = value.strip()
                if value.lower() == 'true':
                    config_dict[key] = True
                elif value.lower() == 'false':
                    config_dict[key] = False
                elif is_int(value):
                    config_dict[key] = int(value)
                elif is_float(value):
                    config_dict[key] = float(value)
                elif key == "instance":
                    config_dict[key] = value
                else:
                    print(f"Invalid value for key '{key}': '{value}' is not a valid number or boolean.")
    return config_dict
