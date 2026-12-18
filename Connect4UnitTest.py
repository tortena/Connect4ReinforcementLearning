import unittest
import Connect4

class TestConnectFourBoard(unittest.TestCase):

    # Arranges player 1's pieces in all the possible winning arrangements. The test determines whether
    # the 'checkGameOver()' method recognises all of these
    def testWinningPositions(self):
        
        board = Connect4.ConnectFourBoard()

        # Horizontal placement    

        # The left-most piece can be 4 possible x positions (board is 7-wide)  
        for x_start in range(0,4): 
            # Left-most y position can be anywhere for a horizontal win
            for y_start in range(0,6): 
                board.resetBoard()
                for x in range(0, 4):
                    # The board will be filled up with opponent's pieces: checkGameOver only 
                    # sees if the current_player is winning
                    board.switchCurrentPlayer() 
                    for y in range(y_start):
                        board.placePiece(x+x_start)
                    
                    board.switchCurrentPlayer()
                    board.placePiece(x+x_start) # Top row pieces
                
                self.assertEqual(board.checkGameOver(), "win")
        
        # Diagonal up-right
        for x_start in range(0,4):
            for y_start in range(0,3):
                board.resetBoard()
                for x in range(0, 4):
                    board.switchCurrentPlayer() 
                    for y in range(y_start + x):
                        board.placePiece(x+x_start)
                    
                    board.switchCurrentPlayer()
                    board.placePiece(x+x_start) # Top row pieces
                
                self.assertEqual(board.checkGameOver(), "win")


        # Diagonal down_right
        for x_start in range(0,4):
            for y_start in range(0,3):
                board.resetBoard()
                for x in range(0, 4):

                    board.switchCurrentPlayer() 
                    for y in range(y_start + (3-x)):
                        board.placePiece(x+x_start)
                    
                    board.switchCurrentPlayer()
                    board.placePiece(x+x_start) # Top row pieces
                
                self.assertEqual(board.checkGameOver(), "win")

        # Vertical                   
        for x_start in range(0,7): # Can start anywhere
            for y_start in range(0,3):
                board.resetBoard()
                board.switchCurrentPlayer()
                for y in range(y_start):
                    board.placePiece(x_start)
                
                board.switchCurrentPlayer()
                for move in range(4):
                    board.placePiece(x_start)
                
                self.assertEqual(board.checkGameOver(), "win")

    def testDrawingPosition(self):

        board = Connect4.ConnectFourBoard()

        drawing_position = [[1,-1,1,-1,1,-1,1],
                        [1,-1,1,-1,1,-1,1],
                        [-1,1,-1,1,-1,1,-1],
                        [-1,1,-1,1,-1,1,-1],
                        [1,-1,1,-1,1,-1,1],
                        [1,-1,1,-1,1,-1,1]]
        
        almost_drawing_position =   [[1,-1,1,-1,1,-1,0],
                                    [1,-1,1,-1,1,-1,1],
                                    [-1,1,-1,1,-1,1,-1],
                                    [-1,1,-1,1,-1,1,-1],
                                    [1,-1,1,-1,1,-1,1],
                                    [1,-1,1,-1,1,-1,1]]
        
        board.setBoardState(drawing_position)
        self.assertEqual(board.checkGameOver(), "draw")

        board.setBoardState(almost_drawing_position)
        self.assertNotEqual(board.checkGameOver(), "draw")

if __name__ == '__main__':
    unittest.main()