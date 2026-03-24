from typing import Literal
import matplotlib.pyplot as plt
from Utils import rasterplot

# ==========
#   Cell
# ==========
"""Define limits for a partition (left, right, bottom, up)"""
class Cell:
	def __init__(self,t_min:int|float,t_max:int|float,ch_min:int|float,ch_max:int|float):
		self.t_min   = round(t_min,2)
		self.t_max  = round(t_max,2)
		self.ch_min = round(ch_min)
		self.ch_max    = round(ch_max)

	def split(self,type,p):
		assert type=='v' or type=='h', 'type must be vertical (v) or horizontal (h)' 
		assert p>0 and p<1, 'p must be between in range ]0,1['
		if type=='v':
			split_ = self.t_min + (self.t_max-self.t_min)*p
			return Cell(self.t_min,split_, self.ch_min,self.ch_max), Cell(split_,self.t_max, self.ch_min,self.ch_max)
		else:
			split_ = self.ch_min + (self.ch_max-self.ch_min)*p
			return Cell(self.t_min,self.t_max,self.ch_min,split_), Cell(self.t_min,self.t_max,split_,self.ch_max)

	def __str__(self):
		return f'({self.t_min}, {self.t_max}, {self.ch_min}, {self.ch_max})'
	
	def __repr__(self):
		return self.__str__()

	def plot(self, color):
		plt.vlines( (self.t_min,self.t_max), self.ch_min,self.ch_max, color=color )
		plt.hlines( (self.ch_min,self.ch_max ), self.t_min,self.t_max, color=color )

# =============
#   PARTITION
# =============
""" Abstract and recursive definition of a partition. A partition can be horizontal or vertical and has a proportion to split the space """
class Partition:
	def __init__(self):
		self.type 	= None
		self.p    	= 0
		self.child1 = None
		self.child2 = None

	def assignPartition(self,type:Literal['v','h'],p:int|float):
		assert type=='v' or type=='h', 'type must be vertical (v) or horizontal (h)' 
		assert p>0 and p<1, 'p must be between in range ]0,1['

		self.type = type
		self.p    = p
		self.child1 = Partition()
		self.child2 = Partition()

	def getGrid(self,cell:Cell):
		if self.type is None:	return [cell]
		else:
			cell1,cell2 = cell.split(self.type,self.p)
			return self.child1.getGrid(cell1) + self.child2.getGrid(cell2)
		
	def findLeafs(self, all_leafs=[], level=1):
		if self.type==None: return [(level,self)]
		else:
			return self.child1.findLeafs(all_leafs, level+1) + self.child2.findLeafs(all_leafs,level+1)
		
	def __len__(self):
		if self.type is None:	return 1
		else:
			return len(self.child1) + len(self.child2)

	def plot(self, cell:Cell, instance=None, color='b'):
		if self.type is None:	cell.plot(color)
		else:
			cell1,cell2 = cell.split(self.type,self.p)
			self.child1.plot(cell1,color=color)
			self.child2.plot(cell2,color=color)
		if instance is not None:
			rasterplot(instance)

