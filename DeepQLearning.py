import NeuralNetworkStructure as NeuralNetworkStructure
import Connect4 as ConnectGame
import numpy as np
import random
import matplotlib.pyplot as plt
import UsefulFunctions as UF

# Kind of like a stack: values are pushed onto the stack, but values can be taken from anywhere within the stack
class ReplayMemory():
    def __init__(self, state_length, size):
        # Creates static arrays for saving training data
        self.__old_states = np.zeros((size, state_length))
        self.__actions = np.zeros(size)
        self.__rewards = np.zeros(size)

        # Pointers to the next space
        self.__state_action_pointer = 0
        self.__reward_pointer = 0

    # Puts 2D array input into a 1D array inside 'old_states'
    def __update_state(self, state, index):
        UF.UtilityFunctions.flatten(state, self.__old_states[index])
   
    def addStateActionPair(self, state, action):
        if self.__state_action_pointer < len(self.__actions):
            self.__update_state(state, self.__state_action_pointer)
            self.__actions[self.__state_action_pointer] = action

            self.__state_action_pointer += 1
           
        else:
            print("ReplayMemory state memory limit reached")
    
    def addReward(self, reward):
        if self.__reward_pointer < len(self.__rewards):
            self.__rewards[self.__reward_pointer] = reward

            self.__reward_pointer += 1

        else:
            print("ReplayMemory reward memory limit reached")
    
    def getState(self, index):
        return self.__old_states[index]

    def getAction(self, index):
        return self.__actions[index]
    
    def getReward(self, index):
        return self.__rewards[index]
    
    def getExperienceLength(self):
        return self.__state_action_pointer
    
    def clearMemory(self):
        self.__state_action_pointer = 0
        self.__reward_pointer = 0

# Explained in design
class DeepQLearningTrainer():
    def __init__(self,inputs,outputs,learning_rate, learning_rate_decay, momentum, epsilon, epsilon_decay, discount_rate, batch_size, batch_num, replay_memory_length):
        # Random network is used as a placeholder network when doing games against an opponent doing random moves (never actually plays)
        self.__random_network = NeuralNetworkStructure.NeuralNetwork(inputs,outputs,4,HIDDEN_NODES=35)
        self.__past_games = ReplayMemory(inputs, replay_memory_length)
        self.__training_game = ConnectGame.ConnectFourBoard()
        self.__INPUTS = inputs
        self.__OUTPUTS = outputs
        self.__STARTING_LEARNING_RATE = learning_rate
        self.__learning_rate = learning_rate
        self.__LEARNING_RATE_DECAY = learning_rate_decay
        self.__MOMENTUM = momentum
        self.__EPSILON = epsilon
        self.__EPISILON_DECAY = epsilon_decay
        self.__DISCOUNT_RATE = discount_rate
        self.__BATCH_SIZE = batch_size
        self.__BATCH_NUM = batch_num
        self.__training_scores = []
        self.__loss_scores = []

        # Directories are used for saving and retriving neural networks
        self.__saved_network_directory = "AIFolder/TrainingNetwork"
        # Initialises the starting neural network
        self.__current_network = NeuralNetworkStructure.NeuralNetwork(inputs,outputs,4,HIDDEN_NODES=35)
        self.__opponent_network = self.__current_network

        # Reusing static arrays for training data is much more memory efficient
        self.__flattened_vector = np.zeros((1,self.__INPUTS))

        self.__training_states = np.zeros((batch_size,self.__INPUTS))
        self.__training_actions = np.zeros((1,batch_size))
        self.__training_rewards = np.zeros((1,batch_size))
    
    # Creates a random decision
    def __epsilonDecision(self):
        return random.choices([False, True], weights= [1 - self.__EPSILON, self.__EPSILON])
    
    # Allows a different AI_n
    def setDirectory(self, new_directory):
        self.__saved_network_directory = new_directory
    
    def __networkForwardPass(self, input_shape, network, valid_outputs):
        # Normalises a 2D input array into a single vector so that it can be processed by the neural network
        UF.UtilityFunctions.flatten(input_shape, self.__flattened_vector[0])
        output = network.forward(self.__flattened_vector)        

        # ArgMax chooses the highest value from an array (i.e the network's preferred move)
        return UF.ArgMax.activate(output, valid_outputs)
    
    def takeAction(self, input_shape, valid_outputs):
        return self.__networkForwardPass(input_shape,self.__current_network, valid_outputs)
    
    # Lets the network make smaller, more refined steps as training goes on
    def __decayLearningRate(self, step):
        self.__learning_rate = self.__STARTING_LEARNING_RATE * (1/(step*(1+self.__LEARNING_RATE_DECAY)))
    
    # Reduces network exploration during training
    def __decayEpsilon(self):
        self.__EPSILON *= self.__EPISILON_DECAY
    
    def selfPlay(self, opponent, RANDOM_OPPONENT):
        
        game = self.__training_game
        game.resetBoard()
        currentPlayer = random.choices(["current_network", "opponent"], weights= [0.5,0.5])
        
        game_length = 0
        
        while game.checkGameOver() == "continue":
            # Switching the current player
            currentPlayer = "current_network" if currentPlayer == "opponent" else "opponent"
            # The neural network can only be trained from its own perspective: this switches 1s and -1s so
            # that the AI always plays as a 1. This is why we do not 'switch player' for the board, only perspectives
            game.switchPerspectives()

            if currentPlayer == "current_network":
                # The current network takes a potentially random action according to the epsilon greedy policy
                if not self.__epsilonDecision()[0]:
                    move = self.takeAction(game.getBoardState(), game.findValidMoves())
                else:
                    move = game.randomMove()

                # Putting the move in replay memory, to be used as training data later
                self.__past_games.addStateActionPair(game.getBoardStateCopy(), move)
                
                game.placePiece(move)
                game_length += 1
            
            else:
                
                if not RANDOM_OPPONENT:
                    move = self.__networkForwardPass(game.getBoardState(),opponent,game.findValidMoves())
                else:
                    move = game.randomMove()
               
                game.placePiece(move)


        if game.checkGameOver() == "draw":
            reward = -1
        elif currentPlayer == "current_network":
            reward = 1
        else:
            reward = -1


        # For every move in the game add a reward depending on game result. Moves earlier in the game are have their rewards discounted, as they
        # have less impact on the game result
        for n in range(game_length):
            self.__past_games.addReward(reward * (self.__DISCOUNT_RATE**(game_length-n-1)))

        # Helpful when doing game tests
        if game.checkGameOver() == "draw":
            return "draw"
        elif currentPlayer == "current_network":
            return "win"
        else:
            return "loss"
    
    def testRandomOpponent(self, game_num):
        wins = 0
        draws = 0
        losses = 0

        for i in range(game_num):
            result = self.selfPlay(self.__random_network,True)
            if result == "win":
                wins += 1
            elif result == "draw":
                draws += 1
            else:
                losses += 1

        self.__training_scores.append(wins)
    
    def displayLossGraph(self):
        x = np.arange(len(self.__loss_scores))
        y = np.array(self.__loss_scores)

        plt.plot(x,y)

        plt.title("Accuracy over Time (Can be erratic if training is short)")
        plt.xlabel("Training step")
        plt.ylabel("MSE - Relative measure of error")

        plt.show()
    
    def displayOpponentTestingGraph(self):
        x = np.arange(len(self.__training_scores))
        y = np.array(self.__training_scores)

        plt.plot(x,y)

        plt.title("Wins per 100 games against a fully random opponent over time")
        plt.xlabel("Training step")
        plt.ylabel("Wins out of 100")

        plt.show()

    def trainingLoop(self, EPOCH_NUMBER, EPOCH_LENGTH, SELF_PLAY_ITERATIONS, RANDOM_OPPONENT):
        
        # Pseudocode algorithm explained in NEA document
        for epoch in range(EPOCH_NUMBER):
            # Save the neural network after every 'epoch' (training generation)
            UF.UtilityFunctions.saveClass(self.__current_network, self.__saved_network_directory)
            # Sets the opponent neural network to the current network - ensures that opponent is at similar level
            self.__opponent_network = UF.UtilityFunctions.retrieveClass(self.__saved_network_directory)
            for training_step in range(EPOCH_LENGTH):
                print(f"Epoch: {epoch+1} out of {EPOCH_NUMBER}, Training step: {training_step+1}, {SELF_PLAY_ITERATIONS} games")
                
                training_proportion = 2
                # While loop ensures that there are enough positions in replay memory for training
                while training_proportion >= 1:
                    for iteration in range(SELF_PLAY_ITERATIONS):
                        self.selfPlay(self.__opponent_network, RANDOM_OPPONENT)
                    # Proportion of positions in ReplayMemory from which to learn
                    training_proportion = self.__BATCH_SIZE*self.__BATCH_NUM/self.__past_games.getExperienceLength()
                
                # Take stratified sample (data every k steps) --> maths explained in design. Provides independence between training samples             
                step = int(1/training_proportion)
                current = random.randrange(0,step)
                
                loss = 0

                # Use a stratified sample to get state, action and reward at given index from 'ReplayMemory' and putting into arrays used as the
                # inputs for neural network training
                for batch in range(self.__BATCH_NUM):
                    count = 0
                    while count < self.__BATCH_SIZE:
                        useful_state = self.__past_games.getState(current)
                        for i in range(len(useful_state)):
                            self.__training_states[count][i] = useful_state[i]


                        self.__training_actions[0][count] = self.__past_games.getAction(current)

                        self.__training_rewards[0][count] = self.__past_games.getReward(current)
                    
                        count+=1
                        current+=step
                    
                    # Inputs the past experiences into the neural network for training as a mini-batch        
                    loss += self.__current_network.train(self.__training_actions, self.__training_states, self.__training_rewards, self.__learning_rate, self.__MOMENTUM)
                
                # Do 100 games against an opponent doing random moves. Lets us graph and look at network performance over time
                self.testRandomOpponent(100)
                # Clear memory of past games, because they have already been used and we do not want to keep them
                self.__past_games.clearMemory()

                # Saves mean loss across the batches, so that we can graph performance
                self.__loss_scores.append(loss/(self.__BATCH_SIZE*self.__BATCH_NUM))

                # Decay learning_rate according to the current training step
                self.__decayLearningRate(training_step + epoch*EPOCH_LENGTH + 1)
            # Reduces randomness over time
            self.__decayEpsilon()

        UF.UtilityFunctions.saveClass(self.__current_network, self.__saved_network_directory)
        


trainer = DeepQLearningTrainer(42,7,0.0001,0.001,0.8,0.9,0.8,0.95,64,8,5000)

# Initial training against a random opponent for 4 epochs - can test for 2 mins to see the graph after a small amount of training
trainer.trainingLoop(2,8,160,True)

# Two graphs that give evidence for initial training
trainer.displayOpponentTestingGraph()
trainer.displayLossGraph()

# Train against a random opponent for 2 opponents and set that as AI opponent level 1
trainer.setDirectory("AIFolder/AI_opponent_1")
trainer.trainingLoop(2,8,160,True)

# Train the AI for multiple generations. Each generation is a different difficulty
for i in range(2, 11):
    trainer.setDirectory("AIFolder/AI_opponent_" + str(i))
    trainer.trainingLoop(2*i,8,160,False)

    trainer.displayOpponentTestingGraph()
    trainer.displayLossGraph()

# Two graphs that show overall training
trainer.displayOpponentTestingGraph()
trainer.displayLossGraph()