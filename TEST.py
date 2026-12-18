# Can use this script to test both training and Connect 4 game
print()
print("There are two choices for testing:")
print("1 - Try training the neural network. Produces a graph after two minutes of initial training. Whole training takes a while")
print("2 - Try the actual game")

done = False
while not done:
    choice = input(">>> ")
    if choice == "1" or choice == "2":
        done = True
    else:
        print()
        print("Use 1 or 2")

if choice == "1":
    # Training Script
    import DeepQLearning
else:
    import Connect4

    game = Connect4.ConnectFour()
    game.playGame()