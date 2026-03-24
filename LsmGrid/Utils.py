import numpy as np
import matplotlib.pyplot as plt
from .Partitions import Partition, Cell
from Data import Dataset
from Utils import fastEval, fastEvalKfold

# =================
#  RANDOMGENERATOR
# =================
""" Generate random partitions for initial solutions """
class RandomGenerator:
	scale = 2
	expo  = 4

	@staticmethod
	def generate():
		new_sol = Partition()
		RandomGenerator.recursiveSplit(new_sol,0)
		return new_sol

	@staticmethod
	def probSplit(level):
		return np.exp(-(level/RandomGenerator.scale)**RandomGenerator.expo)
	
	@staticmethod
	def plotProbs():
		level = np.array([i for i in range(15)])
		y = np.exp(-(level/RandomGenerator.scale)**RandomGenerator.expo)
		plt.plot(level,y)
		plt.grid()
		plt.xlabel('Depth level')
		plt.ylabel('Prob of split')
		plt.title('Prob of split vs depth level')
		conts = f'Scale {RandomGenerator.scale} Expo {RandomGenerator.expo}'
		plt.text(1, 1, conts, horizontalalignment='right', verticalalignment='top', transform=plt.gca().transAxes)

	@staticmethod
	def setConsts(scale:int, expo:int):
		RandomGenerator.scale = scale
		RandomGenerator.expo  = expo

	@staticmethod
	def recursiveSplit(partition:Partition, level:int):
		if np.random.random()<RandomGenerator.probSplit(level):
			type = 'v' if np.random.random()<0.6 else 'h'
			p    = np.round( np.random.uniform(0.3,0.7), 2 )
			partition.assignPartition(type,p)
			RandomGenerator.recursiveSplit( partition.child1, level+1 )
			RandomGenerator.recursiveSplit( partition.child2, level+1 )


# =================
#    SURROGATE
# =================
""" Simply count the amount of spike in every sub-partition and calculates accuracy """

class Surrogate:
	@staticmethod
	def findPartitionIdx(spike, grid:list[Cell]):
		t   = spike[0]
		ch  = spike[1]
		for idx,P in enumerate(grid):
			if (t>=P.t_min) and (t<P.t_max) and (ch>=P.ch_min) and (ch<P.ch_max):
				return idx
		return idx+1
	
	@staticmethod
	def countSpikesPartition(instance, grid:list[Cell]):
		spike_count = [ 0 for _ in range(len(grid)+1) ]
		for spike in instance:
			idx_partition = Surrogate.findPartitionIdx(spike,grid)
			spike_count[idx_partition]+=1
		return spike_count
	
	@staticmethod
	def getState( instances, grid:list[Cell] ):
		return np.array([ Surrogate.countSpikesPartition(instance,grid) for instance in instances ])
	
	@staticmethod
	def estimateFinal(dataset:Dataset, grid:list[Cell]):
		d_train, t_train = dataset.getTrain()
		d_test, t_test   = dataset.getTest()

		states_train = Surrogate.getState(d_train,grid)
		states_test  = Surrogate.getState(d_test,grid)
		return fastEval( states_train, states_test, t_train, t_test )
	
	@staticmethod
	def estimateKfold(dataset:Dataset, grid:list[Cell], metric='mean'):
		data,target = dataset.getTrainFolds()
		states = [ Surrogate.getState(fold,grid) for fold in data ]
		return fastEvalKfold(states, target, metric=metric)