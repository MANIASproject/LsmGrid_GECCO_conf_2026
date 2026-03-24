from eBallena import eBallena
from .Partitions import Cell
from Utils import fastEval, fastEvalKfold, Parallel

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

class LsmGrid:
	# =======================================
	#  SIMULATION (E-BALLENA) CONFIGURATION
	# =======================================
	config = None

	@staticmethod
	def setConfig(n_inputs=64, n_neu=2, tau=100, max_sim_time=1_000, refractory_time=0.5, threshold=-55):
		LsmGrid.config = eBallena.createConfig(n_inputs, n_neu, tau, max_sim_time, refractory_time, threshold)
	# ========================
	#      SIMULATE GRID
	# ========================
	""" Methods related with grid simulations """
	@staticmethod
	def filterSpikes(instance, cell:Cell):
		spikes_in_partition = []
		for spike in instance:
			t   = spike[0]
			idx = spike[1]
			if (t>=cell.t_min) and (t<cell.t_max) and (idx>=cell.ch_min) and (idx<cell.ch_max):
				spikes_in_partition.append( spike )
		return spikes_in_partition

	@staticmethod
	def connectPartition(cell:Cell, w:tuple):
		syn = []
		for pre in range(cell.ch_min, cell.ch_max):
			for post in range(len(w)):
				syn.append( (pre,post,w[post]) )
		return syn
	
	@staticmethod
	def getGridState(instance, grid:list[Cell], weights:tuple):
		assert LsmGrid.config is not None,'config no configurado'
		grid_state = []
		for cell in grid:
			input_spikes = LsmGrid.filterSpikes(instance,cell)
			
			syn_in = LsmGrid.connectPartition( cell, weights )
			s = eBallena.simulate(LsmGrid.config, input_spikes, syn_in, [], mode='STATE' )
			grid_state.append( s )
		return np.concatenate( grid_state )
	
	@staticmethod
	def getState(instances, grid, weights):
		return np.array([ LsmGrid.getGridState(instance,grid,weights) for instance in instances ])
	
	@staticmethod
	def getFinal( dataset, grid, weights ):
		states_train = []
		for instance in tqdm(dataset.d_train): 
			states_train.append( LsmGrid.getGridState(instance, grid, weights) )
		states_train = np.array(states_train)

		states_test = []
		for instance in tqdm(dataset.d_test): 
			states_test.append( LsmGrid.getGridState(instance, grid, weights) )
		states_test = np.array(states_test)

		acc = fastEval( states_train, states_test, dataset.t_train, dataset.t_test )
		return acc, states_test.sum(axis=1).mean().round()
	
	# ========================
	#      FIND POOLING
	# ========================
	@staticmethod
	def plotWeightMap(weights, fitness):
		xs = np.unique(weights[:,0])
		ys = np.unique(weights[:,1])
		nx = xs.size
		ny = ys.size

		Z = np.zeros((ny, nx))
		for i in range(len(weights)):
			x, y = weights[i]
			ix = np.where(xs == x)[0][0]
			iy = np.where(ys == y)[0][0]
			Z[iy, ix] = fitness[i]
			Z[ix, iy] = fitness[i]

		plt.imshow(Z, origin='lower',
				extent=[xs.min(), xs.max(), ys.min(), ys.max()],
				aspect='equal')
		plt.colorbar()

	@staticmethod
	def evaluateWeights(dataset, grid, weights):
		data, target = dataset.getTrainFolds()
		states = [ LsmGrid.getState(fold, grid, weights) for fold in data ]
		return fastEvalKfold(states, target)
	
	@staticmethod
	def gridSearch(dataset, grid, w_min, w_max, n_samples=3, n_process=3, plot=False):

		wrapper = lambda w: LsmGrid.evaluateWeights(dataset, grid, w)[0]
		w_range = np.linspace( w_min, w_max, num=n_samples)

		weights = []
		for i1 in range(0,len(w_range)):
			for i2 in range(i1,len(w_range)):
				weights.append( (w_range[i1], w_range[i2]) )
		weights = np.array(weights)

		parallel = Parallel(wrapper, n_processes=n_process)
		fitness = np.array(parallel.evaluateY(weights))
		if plot:
			LsmGrid.plotWeightMap(weights,fitness)
		
		best_weight, best_fitness = sorted( [ (w,f) for w,f in zip(weights, fitness) ], key=lambda item:item[1] )[-1]
		return best_weight, best_fitness
		