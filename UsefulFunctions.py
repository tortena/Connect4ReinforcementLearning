from abc import ABC, abstractmethod
import math
import numpy as np
import pickle
import copy

class UndefinedDerivative(Exception):
    pass

# I expect arrays as inputs
class ActivationFunction(ABC):
    
    # This is a procedure
    @abstractmethod
    def activate():
        pass
    
    # This is a function (so as to not lose data)
    @abstractmethod
    def findDerivative():
        pass

class RectifierFunction(ActivationFunction):
 
    @staticmethod
    def activate(x):
        try:
            for i in range(len(x[0])):
                x[0][i] = max(0,x[0][i])
        except TypeError:
            print("Array input expected for activation functions")
        
    
    @staticmethod
    def findDerivative(x):
        try:
            new = x.copy()
            for i in range(len(x)):
                for j in range(len(x[0])):
                    if new[i][j] <= 0:
                        new[i][j] = 0
            return new
        except TypeError:
            print("Array input expected for activation functions")

        

class Linear(ActivationFunction):

    @staticmethod
    def activate(x):
        pass
    
    @staticmethod
    def findDerivative(x):
        try:
            return x.copy()
        except TypeError:
            print("Array input expected for activation functions")

# Finds the index of the highest value in an array
class ArgMax(ActivationFunction):

    @staticmethod
    def activate(x, valid_outputs):
        try:
            highest = -100
            index = -1

            for i in range(len(x[0])):
                if x[0][i] > highest and i in valid_outputs:
                    highest = x[0][i]
                    index = i

            return index

        except TypeError:
            print("Array input expected for activation functions")
    
    # argmax has no derivative
    @staticmethod
    def findDerivative():
        raise UndefinedDerivative
    

# I expect arrays as inputs
class CostFunction(ABC):

    # Procedure
    @abstractmethod
    def findCost():
        pass
    
    # Function
    @abstractmethod
    def findCostDerivative():
        pass

'''
Takes a batch (x) as input. This batch contains many output arrays from the neural network, as the neural network inputs and outputs in batches.

Note: MSE actually refers to the mean squared error of all the elements in a single output array. However, due to the nature of the problem (Connect 4)
we only know the error of the move that was chosen. Therefore
'''
class MSE(CostFunction): 

    # The mean squared error (MSE) must be taken to find the average squared error for a single output.
    @staticmethod
    def findCost(x,output_index,observed):
        
        cost_sum = 0

        for y in range(len(x)):
            for i in range(len(x[0])):
                if i == int(output_index[0][y]):    
                    # Squared difference --> (observed - predicted)^2  
                    cost_sum += (observed[0][y] - x[y][i])**2
        
        # Dividing for the mean 
        return cost_sum/len(x)

    @staticmethod
    def findCostDerivative(x,output_index,observed):
        # Creating a new array with the same shape as x but with 0s, as we want an array containing the derivatives of attempted moves, but 0s for
        # moves not tried by the computer (as no change should be done by the neural network for them). 
        new = np.zeros_like(x)

        for y in range(len(new)):
            for i in range(len(new[0])):
                if i == int(output_index[0][y]):
                    # Derivative of squared difference --> d/dx(x^2) = 2x      
                    new[y][i] = 2*(x[y][i] - observed[0][y])
        
        return new
    
class UtilityFunctions():
    
    # Takes a 2D array/list 'input_shape' and puts its values into a 1D 'output_array'. Neural network requires 1D input.
    @staticmethod
    def flatten(input_shape, output_array):
        for y in range(len(input_shape)):
            for x in range(len(input_shape[0])):
                output_array[y*len(input_shape[0]) + x] = input_shape[y][x]
    
    @staticmethod
    def checkInRange(start, end, num):
        return start <= num and end >=num
    
    # Saves/retrieves the neural network for training and playing
    @staticmethod
    def saveClass(class_to_be_saved, file_directory):
        with open(file_directory, "wb") as network_file:
                pickle.dump(class_to_be_saved, network_file)

    @staticmethod
    def retrieveClass(file_directory):
        with open(file_directory, "rb") as network_file:
            return pickle.load(network_file)
    
    # Deep copy - Recursive algorithm that is required to copy multi-dimensional lists, as opposed to a shallow copy. This means that the copy
    # does not cointain pointers instead of arrays
    @staticmethod
    def makeDeepCopy(to_copy):
        return copy.deepcopy(to_copy)