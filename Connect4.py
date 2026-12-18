import random
import numpy as np
import UsefulFunctions as UF
import NeuralNetworkStructure as NeuralNetworkStructure

class ConnectFour():
    def __init__(self):
        self.__game = ConnectFourBoard()
        self.__state = "menu"

        self.__user_rating = 0 # The highest-rated AI that the player has beaten
        self.__total_score = 0 # Sum of all defeated opponent ratings

        self.__game_history = GameHistoryStack(21)

        self.__talking_AI = "ON" # Determines whether the AI gives messages while playing
        self.__progression_mode = "ON" # Determines whether the player has to defeat AI levels sequentially
        self.__undoes_rule = "3 undoes" # "Infinite undoes" or "3 undoes" or "No undoes"

        self.__score_milestones = [5,10,20,50]
        self.__milestones_achieved = [False,False,False,False]

        # A list of randomly chosen AI_chats for the game
        self.__AI_chats = ["That was a great move. For a human.","My strategy is clear.", "Your loss is now inevitable.", "You clearly need to practise.","I would be embarrassed to play such a pathetic move.","I don't feel emotions, but if I did I would get bored from playing against you.","*yawn*","You are no match for me.", "What a joke for a strategy.","My maker never told me I would play such easy opponents.", "I was trained to give a challenge. This is just an onslaught.","One day you might be able to stand up for yourself. Today is not that day.","If I could, I would be laughing at that move right now."]

        self.__flattened_board = np.zeros((1,42))
        self.__saved_AI_directory = "AIFolder/AI_opponent_" # need to add the difficulty number at the end of the string

        # Initialising a new network - not necessary, but shows that __AI_opponent holds a NeuralNetwork object
        self.__AI_opponent = NeuralNetworkStructure.NeuralNetwork(42,7,4,HIDDEN_NODES=35)
        self.__AI_difficulty = 0
    
    def __makeAIMove(self):
        # Normalises a multi-dimensional input array into a single vector so that it can be processed
        UF.UtilityFunctions.flatten(self.__game.getBoardState(), self.__flattened_board[0])
        output = self.__AI_opponent.forward(self.__flattened_board)

        return UF.ArgMax.activate(output, self.__game.findValidMoves())
    
    def __uploadOpponent(self, difficulty):
        self.__AI_opponent = UF.UtilityFunctions.retrieveClass(self.__saved_AI_directory + str(difficulty))
    
    def inputNumCheck(self, start, end, choice):
        # Presence check
        if choice == "":
            return False
        
        # Check if each character is an integer character
        for char in choice:
            # Ascii values for 0 and 9 (48 and 57): if they are not in this range, it is not an integer
            if ord(char) < 48 or ord(char) > 57:
                return False
        
        # Range check
        if not UF.UtilityFunctions.checkInRange(start, end, int(choice)):
            return False

        return True
    
    def __achieveMilestone(self):
        # Checking for milestones
        for i in range(len(self.__milestones_achieved)):
            if self.__total_score >= self.__score_milestones[i] and self.__milestones_achieved[i] == False:
                if i == len(self.__milestones_achieved) - 1:
                    # Special message if the final milestone is achieved.
                    print(f"You just achieved the final milestone for achieving a score of {self.__score_milestones[i]}. That is amazing!")
                else:
                    print(f"You just achieved a milestone for reaching a score of {self.__score_milestones[i]}. Well done!")
                
                self.__milestones_achieved[i] = True
    
    # Choose a random chat dialogue from the '__AI_chats_' list
    def __makeBotTalk(self):
        if self.__talking_AI == "ON":
            print(random.choice(self.__AI_chats))

    def playGame(self):

        print("Welcome to Connect 4!")

        while self.__state != "end":
            if self.__state == "menu":
                print()
                print("Welcome to Main Menu.")
                print()
                print(f"Rating: {self.__user_rating}")
                print(f"Total score: {self.__total_score}")
                print()

                # Checks for a score milestone and prints a congratulaltions
                self.__achieveMilestone()

                print()
                print("Choose an option")
                print("1: Create game")
                print("2: Settings")
                print("3: Exit game")

                choice = input(">>> ")

                while not self.inputNumCheck(1,3,choice):
                    print("This is an invalid input. Please choose one of the specified options.")
                    choice = input(">>> ")

                if int(choice) == 1:
                    self.__state = "create game"
                if int(choice) == 2:
                    self.__state = "settings"
                if int(choice) == 3:
                    self.__state = "end"
            
            # Settings
            if self.__state == "settings":
                print()
                print("Welcome to Settings.")
                print()
                print(f"Talking AI: {self.__talking_AI}")
                print(f"Undoes rule: {self.__undoes_rule}")
                print(f"Progression mode: {self.__progression_mode}")
                print()
                print("Choose an option")
                print("1: Toggle Talking AI")
                print("2: Adjust undoes rule")
                print("3: Toggle progression mode")
                print("4: Return to Main Menu")

                choice = input(">>> ")

                while not self.inputNumCheck(1,4,choice):
                    print("This is an invalid input. Please choose one of the specified options.")
                    choice = input(">>> ")

                if int(choice) == 1:
                    self.__talking_AI = "ON" if self.__talking_AI == "OFF" else "OFF"
                if int(choice) == 2:
                    print()
                    print("Choose a new status")
                    print("1: No undoes")
                    print("2: 3 undoes")
                    print("3: Infinite undoes")

                    undo_choice = input(">>> ")

                    while not self.inputNumCheck(1,3,undo_choice):
                        print("This is an invalid input. Please choose one of the specified options.")
                        undo_choice = input(">>> ")
                    
                    if int(undo_choice) == 1:
                        self.__undoes_rule = "No undoes"
                    if int(undo_choice) == 2:
                        self.__undoes_rule = "3 undoes"
                    if int(undo_choice) == 3:
                        self.__undoes_rule = "Infinite undoes"

                if int(choice) == 3:
                    self.__progression_mode = "ON" if self.__progression_mode == "OFF" else "OFF"
                if int(choice) == 4:
                    self.__state = "menu"

            # Create a game
            if self.__state == "create game":
                print()
                print("Welcome to Create Game.")
                print()
                print("Choose an option:")
                if self.__progression_mode == "OFF" or self.__user_rating == 10:
                    highest_available_AI = 10
                else:
                    highest_available_AI = self.__user_rating + 1

                print(f"1 to {str(highest_available_AI)}: Choose an AI difficulty")
                print(f"11: Return to Main Menu")

                choice = input(">>> ") 

                while not self.inputNumCheck(1,highest_available_AI,choice) and not self.inputNumCheck(11,11,choice):
                    print("This is an invalid input. Please choose one of the specified options.")
                    choice = input(">>> ")

                if self.inputNumCheck(1,highest_available_AI,choice):
                    self.__uploadOpponent(int(choice))
                    self.__AI_difficulty = int(choice)
                    self.__state = "play game"
                else:
                    self.__state = "menu"
            
            # Initialise the game
            if self.__state == "play game":
                print()
                print("Welcome to the game!") 
                print(f"You are playing against an AI of difficulty {self.__AI_difficulty}")
                player_second = random.choices(["player", "opponent"], weights= [0.5,0.5])[0]

                print()
                if player_second == "opponent":
                    print("You will go first.")
                else:
                    print("The AI will go first.")

                result = self.__gameLoop(player_second)

                print(f"That was a {result}!")

                if result == "win":
                    self.__user_rating = max(self.__user_rating,self.__AI_difficulty)

                    if self.__undoes_rule == "No undoes":
                        self.__total_score += self.__AI_difficulty * 3
                    elif self.__undoes_rule == "3 undoes":
                        self.__total_score += self.__AI_difficulty * 2
                    else:
                        self.__total_score += self.__AI_difficulty

                self.__state = "menu"

        print("Thanks for playing!")

    def __gameLoop(self, second_player):
        
        self.__game_history.resetHistory()
        self.__game.resetBoard() 

        currentPlayer = second_player
        # The neural network can only play from the perspective of player 1, so the perspective may or may not have to changed depending on who starts
        perspective_change = currentPlayer == "opponent"

        if self.__undoes_rule == "No undoes":
            undoes_left = 0
        elif self.__undoes_rule == "3 undoes":
            undoes_left = 3
        else:
            # For infinite undoes
            undoes_left = -1


        while self.__game.checkGameOver() == "continue":
            # Switching the current player
            currentPlayer = "player" if currentPlayer == "opponent" else "opponent"

            if perspective_change == True:
                # The AI can only play from a single perspective
                self.__game.switchPerspectives()
            else:
                self.__game.switchCurrentPlayer()

            # Make moves
            if currentPlayer == "player":
                move_chosen = False
                while not move_chosen:
                    self.__game.displayBoard()
                    print("Choose a column from 1 to 7 or 8 for an undo")
                    print("Choose 9 to return to main menu")
                    move = input(">>> ")
                    valid_move = False

                    while not valid_move:
                        while not self.inputNumCheck(1,7,move) and not self.inputNumCheck(9,9,move) and not (self.inputNumCheck(8,8,move) and self.__game_history.getGameLength() > 0 and undoes_left != 0):
                            if self.inputNumCheck(8,8,move) and self.__game_history.getGameLength() == 0:
                                print("You cannot undo at the start of the game! Please try again: ")
                            elif self.inputNumCheck(8,8,move) and undoes_left == 0:
                                print("You have no undoes left! Please try again: ")
                            else:
                                print("This is an invalid input. Please choose one of the specified options.")
                            
                            move = input(">>> ")
                                           
                        if int(move) == 8:
                            valid_move = True
                        elif int(move) == 9:
                            return "game unfinished"
                        elif self.__game.checkValidMove(int(move)-1):
                            valid_move = True
                        else:
                            print("That column is full! Try to pick somewhere else to play.")
                            move = input(">>> ")
                    
                    
                    if int(move) == 8:
                        # Undo
                        self.__game.setBoardState(self.__game_history.popState())
                        undoes_left -= 1                        

                        if undoes_left >= 0:
                            print()
                            print(f"You have {str(undoes_left)} undoes left")
                        else:
                            print("You have infinite undoes left")

                    else:
                        # Do move
                        self.__game_history.pushState(self.__game.getBoardStateCopy())
                        self.__game.placePiece(int(move) - 1)
                        move_chosen = True
            
            else:
                move = self.__makeAIMove()
                
                self.__game.placePiece(move)

                # Does not say anything at the begininng of the game
                if self.__game_history.getGameLength() > 1:
                    self.__makeBotTalk()

        self.__game.displayBoard()

        if self.__game.checkGameOver() == "draw":
            return "draw"
        elif currentPlayer == "player":
            return "win"
        else:
            return "loss"

class ConnectFourBoard():
    def __init__(self):
        self.__board = [[0,0,0,0,0,0,0],
                        [0,0,0,0,0,0,0],
                        [0,0,0,0,0,0,0],
                        [0,0,0,0,0,0,0],
                        [0,0,0,0,0,0,0],
                        [0,0,0,0,0,0,0]]
        
        self.__current_player = 1
        self.__last_move = 0

    def displayBoard(self):
        for y in range(len(self.__board)):
            print()

            print("|", end="")
            for x in range(len(self.__board[0])):
                if self.__board[y][x] == 1:
                    print("O|", end="")
                elif self.__board[y][x] == -1:
                    print("X|", end="")
                else:
                    print(" |", end="")
        print()
        print()
    
    # Checks to see if the last move caused someone to win - more efficient than checking the whole board
    def __checkCurrentPlayerWin(self):
        x = self.__last_move
        y = 8
        for i in range(0,6):
            if y > i:
                if self.__board[i][self.__last_move] != 0:
                    y = i
        directions = [(-1,-1),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
        won = False
        for dy, dx in directions:
            count = 0
            for i in range(-3,4,1):
                if UF.UtilityFunctions.checkInRange(0,6,x + i*dx) and UF.UtilityFunctions.checkInRange(0,5,y + i*dy):
                    if self.__board[y + i*dy][x + i*dx] == self.__current_player:
                        count += 1
                        if count == 4:
                            won = True
                    else:
                        count = 0
            
        return won
    
    def checkGameOver(self):
        draw = True
        # Checks the top row to see if there are any empty spaces - if there are none, then the game is a draw
        for i in range(0,7):
            if self.__board[0][i] == 0:
                draw = False
        
        # Outputs: draw, win, continue
        if draw:
            return "draw"
        elif self.__checkCurrentPlayerWin():
            return "win"
        else:
            return "continue"
    
    def switchCurrentPlayer(self):
        self.__current_player = 1 if self.__current_player == -1 else -1

    # Checks if move is valid - takes inputs (0 to 6)
    def checkValidMove(self,move):
        return self.__board[0][move] == 0

    def findValidMoves(self):
        # A set containing all possible moves
        possible_moves = {0,1,2,3,4,5,6}

        for i in range(0,7):
            if not self.checkValidMove(i):
                possible_moves.remove(i)
        
        return possible_moves
    
    def randomMove(self):    
        return random.choice(list(self.findValidMoves()))
    
    # Place a piece by checking for the last available square - input must be valid
    def placePiece(self,move):
        y = 5
        for i in range(0,6):
            if y >= i:
                if self.__board[i][move] != 0:
                    y = i -1
        
        self.__board[y][move] = self.__current_player
        self.__last_move = move
    

    # Returns the board state
    def getBoardState(self):       
        return self.__board
    
    def getBoardStateCopy(self):
        return UF.UtilityFunctions.makeDeepCopy(self.__board)

    def setBoardState(self, state):
        self.__board = state
    
    def getCurrentPlayer(self):
        return self.__current_player
    
    # Resets the board by setting every square to 0
    def resetBoard(self):
        for y in range(len(self.__board)):
            for x in range(len(self.__board[0])):
                self.__board[y][x] = 0

        self.__current_player = 1
    
    # Useful for training the AI, so that they always play as '1'. 
    def switchPerspectives(self):
        for y in range(len(self.__board)):
            for x in range(len(self.__board[0])):
                if self.__board[y][x] == -1:
                    self.__board[y][x] = 1
                elif self.__board[y][x] == 1:
                    self.__board[y][x] = -1
    
    def getLastMove(self):
        return self.__last_move

class GameHistoryStack():
    def __init__(self, length):
        self.__states = [None]*length
        self.__stack_pointer = 0
    
    def pushState(self,state):
        if self.__stack_pointer >= len(self.__states):
            raise Exception("UndoStackOverflowError")
        else:
            self.__states[self.__stack_pointer] = state
            self.__stack_pointer += 1
    
    def popState(self):
        if self.__stack_pointer == 0:
            raise Exception("UndoStackUnderflowError")
        else:
            self.__stack_pointer -= 1
            # Deep copy - Recursive algorithm that is required to copy multi-dimensional lists, as opposed to a shallow copy. This means that 
            # the copy cointains arrays instead of pointers
            return UF.UtilityFunctions.makeDeepCopy(self.__states[self.__stack_pointer])
    
    def getGameLength(self):
        return self.__stack_pointer
    
    def resetHistory(self):
        self.__stack_pointer = 0