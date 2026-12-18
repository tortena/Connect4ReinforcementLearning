import numpy as np
import UsefulFunctions as UF
import random

class Layer():
    def __init__(self, node_num, input_num, activationClass):
        
        self.__activationClass = activationClass

        # Columns are nodes, rows are weights (normally it is represented the other way round, but it must be transposed for matrix multiplication)
        # Initialises static 2D array of weights with random values between -1 and 1
        self.__weights = 0.01 * np.random.randn(input_num, node_num)
        self.__biases = np.zeros((1, node_num))

        self.__d_weights = np.zeros((input_num, node_num))
        self.__d_biases = np.zeros((1, node_num))

        self.__weight_momentums = np.zeros((input_num, node_num))
        self.__bias_momentums = np.zeros((1, node_num))
   
    def calculateOutputs(self, input_values):

        # Matrix multiplication for weights and adds biases
        output = np.dot(input_values,self.__weights) + self.__biases 
        
        self.__activationClass.activate(output)
        return output
    
    def updateParameters(self, learning_rate, momentum):
        # Uses 'momentum' -> takes a certain ratio of the previous update when calculating new update of parameters
        weight_updates = momentum * self.__weight_momentums -learning_rate * self.__d_weights
        bias_updates = momentum * self.__bias_momentums - learning_rate * self.__d_biases

        # Updates weights, biases and their momentums
        self.__weights += weight_updates
        self.__biases += bias_updates

        # Sets momentum values as the parameter updates, so that they can be used for the next parameter update
        self.__weight_momentums = weight_updates
        self.__bias_momentums = bias_updates
    
    def backpropogate(self, input_values, d_activated_outputs):
        # Differentiation by chain rule calculates derivative between output error and parameters
        d_non_activated_outputs = d_activated_outputs * self.__activationClass.findDerivative(np.dot(input_values,self.__weights) + self.__biases)
        # .T transposes the numpy matrix. It is required for comformable matrix multiplication
        d_input_values = np.dot(self.__weights,d_non_activated_outputs.T) 
        self.__d_weights = np.dot(input_values.T,d_non_activated_outputs)
        
        # 'https://machinelearningmastery.com/tutorial-first-neural-network-python-keras/' was used for the np.sum() function
        # Sums a 2D array: axis=0 means that the columns are summed, keepdims=True means that the resulting matrix will be a single row
        self.__d_biases = np.sum(d_non_activated_outputs, axis=0,keepdims= True,)
             
        return d_input_values


class NeuralNetwork():
    def __init__(self, INPUTS, OUTPUTS, HIDDEN_LAYERS, HIDDEN_NODES = 0):
        # Integer number of hidden layers
        self.__HIDDEN_LAYERS = HIDDEN_LAYERS
        # Contains a list of all layers
        self.__network = []

        self.__INPUTS = INPUTS
        self.__OUTPUTS = OUTPUTS

        hidden_node_num = 0
        # Rule of thumb: number of nodes in a hidden layer is 2/3 * inputs + outpus
        if HIDDEN_NODES <= 0:
            hidden_node_num = OUTPUTS + 2*INPUTS//3
        else:
            hidden_node_num = HIDDEN_NODES

        # Layer after input layer has a different number of weights than other hidden layers (hidden_node_num * INPUTS)
        self.__network.append(Layer(hidden_node_num, INPUTS, UF.RectifierFunction))

        # Ensures that there is at least 1 hidden layer
        self.__HIDDEN_LAYERS = max(1, self.__HIDDEN_LAYERS)

        # Adds remaining hidden_layers
        for i in range(1,HIDDEN_LAYERS):
            # Uses ReLU activation function
            self.__network.append(Layer(hidden_node_num, hidden_node_num, UF.RectifierFunction))
        
        # Adding output layer with a linear activation function
        self.__network.append(Layer(OUTPUTS, hidden_node_num, UF.Linear))

    # Forward pass
    def forward(self, input_vector):
        
        output = self.__network[0].calculateOutputs(input_vector)
        for i in range(1, len(self.__network)):
            # Pass output of previous layer as input for the following layer
            output = self.__network[i].calculateOutputs(output)
        
        return output
    
    # Stochastic Gradient Descent - Updates values after average of required weight_changes are found. It means that we do not need to update 
    # values as many times and so is more efficient
    def __SGD(self, layer, learning_rate, momentum):
        self.__network[layer].updateParameters(learning_rate, momentum)
    
    # Backpropogration - Trains using mini-batches, so all inputs should be arrays
    def train(self, actions, states, q_values, learning_rate, momentum):
        # A list containing the input for each layer. This is required to calculate weight derivatives
        layer_inputs = [states]
        for i in range(0,len(self.__network)-1):
            # The input of one layer is the output of the last
            layer_inputs.append(self.__network[i].calculateOutputs(layer_inputs[i]))
       
        loss_derivative = UF.MSE.findCostDerivative(self.__network[-1].calculateOutputs(layer_inputs[-1]),actions,q_values)

        # The output layer uses the derivate of the loss as the derivative of its outputs
        d_input_values = self.__network[-1].backpropogate(layer_inputs[-1],loss_derivative)

        # Backpropogation goes backwards from the end, using the next layer's input derivative as a layer's own output derivative
        for i in range(len(layer_inputs) -2, -1, -1):
            d_input_values = self.__network[i].backpropogate(layer_inputs[i],d_input_values.T)
        
        # Update weights, biases and momentums once all derivatives are calculated
        for layer in range(len(self.__network)):
            self.__SGD(layer, learning_rate, momentum)
        
        # Returning the loss lets us graph the neural network's progress
        return UF.MSE.findCost(self.__network[-1].calculateOutputs(layer_inputs[-1]),actions,q_values)