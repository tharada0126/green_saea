import subprocess
import numpy as np
import os

min_interval = 5
max_interval = 60
DIMENSION = 190

def evaluate_solution(s, instance):
    # run sumo-simulator with the new tl.txt
    # execute ./sumo-wrapper instanceFiles/malaga.txt tl.txt result.txt with subprocess
    # write tl.txt
    with open("tl.txt", "w") as fw:
      for v in s:
        fw.write(f"{v} ")
    proc = subprocess.run(["./sumo-wrapper", f"instanceFiles/{instance}.txt", "tl.txt", "result.txt"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    fitness = np.inf
    with open("result.txt", "r") as fr:
      # find line end with '// Fitness'
      for line in fr:
        if "Fitness" in line:
          fitness = float(line.split(' ')[0])
          break
    # remove tl.txt and result.txt
    os.remove("tl.txt")
    os.remove("result.txt")
    return fitness

def get_dimension_from_instance(instance):
  if instance == "malaga":
    return 190
  elif instance == "stockholm":
    return 370
  elif instance == "paris":
    return 378
  else:
    raise ValueError("Invalid instance")
  
if __name__ == "__main__":
    import random
    random.seed(0)
    sol = []
    for i in range(DIMENSION):
        if i % 2 == 0:
            sol.append(random.randint(min_interval, max_interval))
        else:
            sol.append(4)
    print(evaluate_solution(sol))