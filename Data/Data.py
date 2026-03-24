import tonic
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

from tqdm import tqdm
import pickle
from abc import ABC, abstractmethod

import os
import librosa


class Dataset(ABC):
	@abstractmethod
	def preProcessAndSave(self, random_state):
		""" Preprocess the data and save it ready for use """
		pass
	
	@abstractmethod
	def load(self):
		""" Load the preprocessed data """
		pass
	
	@abstractmethod
	def getTrain(self):
		""" Get all the training data """
		pass

	@abstractmethod
	def getTrainFolds(self):
		""" Get the training data split into folds """
		pass

	@abstractmethod
	def getTest(self):
		""" Get the test data """
		pass

class TIDIGITS(Dataset):
	def __init__(self):
		self.file_route = './Data/tidigits_processed.pickle'
		self.d_train = None
		self.d_test  = None
		self.t_train = None
		self.t_test  = None
		self.folds   = None

	def findMainSignal(self,instance, k=20, th=0.1, goodness_right=0.01, th_up=55, th_bottom=10, plot=False):
		max_t  = 1_500
		offset = 100 # Move the entire graph to the right so that the convolution is not lost if the signal is too close to the left edge

		# ADD ACTIVITY
		only_time = np.array([ 0 for _ in range(max_t) ])
		for t,idx in instance:
			if int(t)+offset<max_t and idx<th_up and idx>th_bottom:
				only_time[ int(t)+offset ] += 1

		# CONVOLUTION
		conv = []
		for i in range(k,max_t-k):
			t = i
			c = 0.01*only_time[t-k:t+k].sum()
			conv.append(c)
		conv = np.concatenate( (np.zeros(k), conv, np.zeros(k)) )

		# FIND ALL PEAKS
		bloques = []
		state   = 'DOWN'
		for t in range(0,max_t):
			if state=='DOWN' and conv[t]>th:
				new_start = t
				state     = 'UP'
			elif state=='UP' and conv[t]<th:
				bloques.append( ( conv[new_start:t].max(), new_start,t) )
				state = 'DOWN'
		_,start,end = sorted( bloques, key=lambda item: item[0]*(item[2]-item[1]), reverse=True )[0]

		# GOODNESS OF THE RIGHT DOWNSLOPE
		for end in range(end,max_t):
			if conv[end]<goodness_right:	break

		return start-offset-15,end-offset
			
	def extractMainSignal(self, instance, start, end):
		return [ (time-start,channel) for time,channel in instance if time>=start and time<=end]
	
	def us_to_ms(self, instance):
		return [ (time/1000,idx) for time,idx,_ in instance ]

	def preProcessAndSave( self, random_state, k=5):
		# LOAD DATA
		d_train = tonic.datasets.NTIDIGITS18(save_to="./Data", train=True, single_digits=True)
		d_test  = tonic.datasets.NTIDIGITS18(save_to="./Data", train=False, single_digits=True)
		d_train,t_train = zip(*d_train)
		d_test ,t_test  = zip(*d_test)

		# PREPROCESS
		""" Preprocess: Convert usec to msec, extract main signal, downsampling """

		rng = np.random.RandomState(random_state)
		d_train_processed	 = []
		for instance in tqdm(d_train):
			instance   = self.us_to_ms(instance)
			instance   = [ (float(t), int(idx)) for t,idx in instance ]
			start, end = self.findMainSignal(instance, k=7, th=0.1, goodness_right=0.01)
			instance   = self.extractMainSignal(instance,start,end)
			instance   = [ spike for spike in instance if rng.random()<0.7 ]
			d_train_processed.append( instance )

		d_test_processed	 = []
		for instance in tqdm(d_test):
			instance   = self.us_to_ms(instance)
			instance   = [ (float(t), int(idx)) for t,idx in instance ]
			start, end = self.findMainSignal(instance, k=7, th=0.1, goodness_right=0.01)
			instance   = self.extractMainSignal(instance,start,end)
			instance   = [ spike for spike in instance if rng.random()<0.7 ]
			d_test_processed.append( instance )

		# GENERATE K-FOLD
		idx_kfold = np.arange(len(t_train))
		idx_kfold = shuffle(idx_kfold, random_state=random_state)
		b = np.linspace(0,len(idx_kfold),k+1, dtype=np.int32)

		folds = []
		for i in range(k):
			folds.append( idx_kfold[b[i]:b[i+1]] )

		# SAVE
		dataset = {'d_train':d_train_processed, 'd_test':d_test_processed, 
			 		't_train':t_train, 't_test':t_test, 'folds':folds}
		
		with open(self.file_route,'wb') as file:
			pickle.dump( dataset,file )
		
		self.d_train = dataset['d_train']
		self.d_test  = dataset['d_test']
		self.t_train = dataset['t_train']
		self.t_test  = dataset['t_test']
		self.folds   = dataset['folds']

	def load(self):
		with open(self.file_route,'rb') as file:
			dataset = pickle.load(file)
		self.d_train = dataset['d_train']
		self.d_test  = dataset['d_test']
		self.t_train = dataset['t_train']
		self.t_test  = dataset['t_test']
		self.folds   = dataset['folds']

	def getTrain(self):
		return self.d_train, self.t_train

	def getTrainFolds(self):
		d = []
		t = []
		for fold in self.folds:
			d.append( [ self.d_train[idx] for idx in fold ] )
			t.append( [ self.t_train[idx] for idx in fold ] )
		return d,t

	def getTest(self):
		return self.d_test, self.t_test


class FSDD(Dataset):
	def __init__(self, time_bin=80, max_spikes=20, n_dim=26, hop_lenght=256):
		self.n_dim 	    = n_dim
		self.time_bin   = time_bin
		self.max_spikes = max_spikes
		self.hop_lenght = hop_lenght

		self.file_route = './Data/fsdd_processed.pickle'
		self.d_train = None
		self.d_test  = None
		self.t_train = None
		self.t_test  = None
		self.folds   = None
	
	def encodeAudio(self,y,sr):
		bins = librosa.feature.mfcc(y=y, sr=sr,n_mfcc=self.n_dim, hop_length=self.hop_lenght, n_fft=2*self.hop_lenght)
		return bins
	
	def normalizeData(self,data_train, data_test):				# data debe tener forma (samples, fetaures, time)
		mins = data_train.min(axis=(0,2), keepdims=True)
		maxs = data_train.max(axis=(0,2), keepdims=True)
		data_train = (data_train - mins) / (maxs - mins + 1e-8)
		data_test  = (data_test  - mins) / (maxs - mins + 1e-8)

		data_test = np.clip(data_test, 0, 1)
		return data_train, data_test

	def binFrecsToSpikeSeries( self, instance, time_bin, max_spikes ):
		"""
		Sample  : bins with frequencies with shape (channels, timesteps). The timesteps represent 
           		  time bins that indicate frequencies, where 1 is the maximum frequency 
		time_bin: How much time each bin will be simulated
		dt		: The delta-time of the simulation
		"""
		assert instance.max()<=1,'Los instances deben venir escalados'

		instance_num_spikes = (instance*max_spikes).astype(np.int32)	# here sample has shape (channels, num_spikes per bin)
		instance_spikes     = []										# sample expressed in spikes

		dt = 0.1	
		for channel_idx, channel in enumerate(instance_num_spikes):	# each channel here is a time serie
			for bin_idx, bin_num_spikes in enumerate(channel):		# each bin is a value that represents the amount of spikes in that time bin
				inicio_bin = bin_idx*time_bin
				fin_bin    = (bin_idx+1)*time_bin-dt
				spikes 	   = np.linspace(inicio_bin,fin_bin,bin_num_spikes,dtype=np.float32) # exact spike times
				for spike_time in spikes: 
					instance_spikes.append( (float(spike_time), channel_idx) )

		return sorted(instance_spikes, key=lambda item:item[0])
	
	def preProcessAndSave(self, random_state, k=5):
		# CARGAR DATOS
		folder = './Data/recordings'
		files = os.listdir(folder)
		data    = []
		target  = []
		for file in tqdm(files):
			y, sr = librosa.load(f'{folder}/{file}', sr=8_000)
			y = librosa.util.fix_length(y, size=3000)
			bins = self.encodeAudio(y,sr) 
			data.append( bins )
			target.append( int(file.split('_')[0]) )


		d_util,d_scale, t_util, t_scale = train_test_split(np.array( data ),np.array(target), train_size=0.8, shuffle=True, stratify=target, random_state=random_state)
		
		# PREPROCESS TRAIN TEST
		"""Note: "If I use d_train to normalize d_test, the k-fold split within d_train would be contaminated. 
		For this reason, I take a small independent subset of d_train to normalize." """
		d_scale, d_util =self.normalizeData(d_scale, d_util)
		d_train_processed,d_test_processed, t_train, t_test = train_test_split( d_util, t_util, train_size=0.8, shuffle=True, stratify=t_util, random_state=random_state)

		d_train_processed = [ self.binFrecsToSpikeSeries( instance, self.time_bin, self.max_spikes ) for instance in d_train_processed]
		d_test_processed  = [ self.binFrecsToSpikeSeries( instance, self.time_bin, self.max_spikes ) for instance in d_test_processed]

		# GENERATE K-FOLD
		idx_kfold = np.arange(len(t_train))
		idx_kfold = shuffle(idx_kfold, random_state=random_state)
		b = np.linspace(0,len(idx_kfold),k+1, dtype=np.int32)

		folds = []
		for i in range(k):
			folds.append( idx_kfold[b[i]:b[i+1]] )

		# SAVE
		dataset = {'d_train':d_train_processed, 'd_test':d_test_processed, 
			 		't_train':t_train, 't_test':t_test, 'folds':folds}
		
		with open(self.file_route,'wb') as file:
			pickle.dump( dataset,file )		

		self.d_train = dataset['d_train']
		self.d_test  = dataset['d_test']
		self.t_train = dataset['t_train']
		self.t_test  = dataset['t_test']
		self.folds   = dataset['folds']

	def load(self):
		with open(self.file_route,'rb') as file:
			dataset = pickle.load(file)
		self.d_train = dataset['d_train']
		self.d_test  = dataset['d_test']
		self.t_train = dataset['t_train']
		self.t_test  = dataset['t_test']
		self.folds   = dataset['folds']
	
	def getTrain(self):
		return self.d_train, self.t_train

	def getTrainFolds(self):
		d = []
		t = []
		for fold in self.folds:
			d.append( [ self.d_train[idx] for idx in fold ] )
			t.append( [ self.t_train[idx] for idx in fold ] )
		return d,t

	def getTest(self):
		""" Test """
		return self.d_test, self.t_test