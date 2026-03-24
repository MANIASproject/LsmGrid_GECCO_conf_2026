from Utils import Parallel
from .Partitions import Partition, Cell
from .Utils import RandomGenerator

import copy
import numpy as np
import matplotlib.pyplot as plt

from typing import List

# =====================
#       HC-GP
# =====================

class Solution:
	def __init__(self, sol, fit):
		self.sol = sol
		self.fit = fit

class HC_GP:
	def __init__(self, objective, cell:Cell, randomGenerator:RandomGenerator, n_process=3, n_children=3 ):
		self.parallel  = Parallel(objective, n_processes=n_process)
		self.cell 	   = cell
		self.n_process = n_process
		self.n_children= n_children

		initial      = self.evaluate( [ randomGenerator.generate() for _ in range(n_children) ] )
		self.history = [ self.survive(initial) ]

	def evaluate(self, partitions:List[Partition]):
		""" Evaluate objective funtion and generate Solution Object """
		grids = [ p.getGrid(self.cell) for p in partitions ]
		fitness = np.array( self.parallel.evaluateY(grids) ).round(3)
		return [Solution(p,fit) for p,fit in zip(partitions,fitness)]
	
	def survive(self,pop:List[Solution]):
		""" Only survive the best """
		return sorted( pop, key=lambda item:item.fit, reverse=True )[0]

	def mutate(self, sol:Partition):
		""" Create a new copy with one partition more """
		new_sol = copy.deepcopy(sol)
		# Find a leaf
		levels, leafs = zip(*new_sol.findLeafs())
		levels = np.array(levels)
		levels = levels.max()-levels + levels.min()
		probs  = levels/levels.sum()
		leaf = np.random.choice(leafs, p=probs)

		# Choice horizontal or vertical
		type = 'v' if np.random.random() < 0.5 else 'h'
		p    = np.round( np.random.uniform(0.3,0.7), 2 )
		leaf.assignPartition(type,p)
		return new_sol
	
	def evolve(self):
		new_sols  = [ self.mutate(self.history[-1].sol) for _ in range(self.n_children) ]
		candidato = self.survive( self.evaluate(new_sols) )
		if candidato.fit > self.history[-1].fit:
			self.history.append( candidato )
		else:
			self.history.append( self.history[-1] )

	def plot(self):
		plt.plot( [ sol.fit for sol in self.history ] )
		plt.grid()
		plt.title(f'g best {self.history[-1].fit}')


