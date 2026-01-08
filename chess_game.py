import pygame
import chess
import numpy as np
import os
from tensorflow.keras.models import load_model  # type: ignore

# Import ONLY the functions/classes you need from new_logic.py
from new_logic import (
    encode_board, 
    MoveMapper, 
    get_legal_mask,
    build_network  # For model architecture validation
)

# ===== YOUR EXISTING GAME CODE with minimal changes =====
# Game settings
WIDTH, HEIGHT = 800, 800
SQUARE_SIZE = WIDTH // 8
fps = 30

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("RL Chess AI - MasterAgent")
clock = pygame.time.Clock()
WHITE = (235, 235, 208)
BLACK = (119, 148, 85)
HIGHLIGHT = (186, 202, 68)

# Load piece images (your existing code)
PIECE_IMAGES = {}
pieces = ['p', 'n', 'b', 'r', 'q', 'k']
colors = ['w', 'b']
for color in colors:
    for piece in pieces:
        try:
            img = pygame.image.load(f'RL model/images/{color}{piece}.png')
            PIECE_IMAGES[f'{color}{piece}'] = pygame.transform.scale(img, (SQUARE_SIZE, SQUARE_SIZE))
        except:
            print(f"Warning: Missing image RL model/images/{color}{piece}.png")

# ===== SIMPLIFIED AGENT FOR GAME =====
class GameMasterAgent:
    def __init__(self, model_path):
        self.move_mapper = MoveMapper()
        self.policy_net = None
        self.model_loaded = False
        
        try:
            self.policy_net = load_model(model_path, compile=False)
            self.model_loaded = True
            print(f"✅ Loaded {model_path}")
        except Exception as e:
            print(f"❌ Failed to load {model_path}: {e}")
    
    def predict(self, board):
        if not self.model_loaded:
            return None, None
        return self.policy_net.predict(np.expand_dims(encode_board(board), 0), verbose=0)
    
    def select_move(self, board):
        if not self.model_loaded:
            return np.random.choice(list(board.legal_moves))
        
        legal_moves = list(board.legal_moves)
        try:
            policy, _ = self.predict(board)
            mask = get_legal_mask(board, self.move_mapper)
            policy[0] *= mask
            if policy[0].sum() > 0:
                policy[0] /= policy[0].sum()
            
            best_idx = np.argmax(policy[0])
            for move in legal_moves:
                if self.move_mapper.encode(move) == best_idx:
                    return move
        except:
            pass
        
        return np.random.choice(legal_moves)

# ===== YOUR EXISTING FUNCTIONS (unchanged) =====
def draw_board(screen):
    for row in range(8):
        for col in range(8):
            color = WHITE if (row + col) % 2 == 0 else BLACK
            pygame.draw.rect(screen, color, pygame.Rect(col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))

def draw_pieces(screen, board):
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            piece_color = 'w' if piece.color == chess.WHITE else 'b'
            piece_type = piece.symbol().lower()
            if f'{piece_color}{piece_type}' in PIECE_IMAGES:
                img = PIECE_IMAGES[f'{piece_color}{piece_type}']
                col = chess.square_file(square)
                row = 7 - chess.square_rank(square)
                screen.blit(img, pygame.Rect(col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))

def square_under_mouse(pos):
    x, y = pos
    col = x // SQUARE_SIZE
    row = y // SQUARE_SIZE
    return chess.square(col, 7 - row)

def get_ai_move(agent, board):
    return agent.select_move(board)

# ===== YOUR MAIN FUNCTION (updated agent init only) =====
def main():
    board = chess.Board()
    selected_square = None
    legal_moves = []
    user_turn = True
    font = pygame.font.SysFont(None, 24)
    explanation_text = "Your turn (White). Click your piece then target square."
    
    # CHANGE THIS LINE ONLY - Load your trained model
    agent = GameMasterAgent("magnus_master_agent.h5.h5")  # Your model path
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN and user_turn and board.turn == chess.WHITE:
                pos = pygame.mouse.get_pos()
                sq = square_under_mouse(pos)
                
                if selected_square is None:
                    piece = board.piece_at(sq)
                    if piece and piece.color == chess.WHITE:
                        selected_square = sq
                        legal_moves = [move.to_square for move in board.legal_moves if move.from_square == selected_square]
                else:
                    move = chess.Move(selected_square, sq)
                    if move in board.legal_moves:
                        san_move = board.san(move)
                        board.push(move)
                        explanation_text = f"You played: {san_move}"
                        user_turn = False
                        selected_square = None
                        legal_moves = []

        # AI TURN
        if not user_turn and board.turn == chess.BLACK and not board.is_game_over():
            move = get_ai_move(agent, board)
            san_move = board.san(move)
            board.push(move)
            explanation_text = f"AI played: {san_move}" if agent.model_loaded else f"AI (random): {san_move}"
            user_turn = True

        # DRAWING (your existing code)
        screen.fill((255, 255, 255))
        draw_board(screen)
        
        if selected_square is not None:
            col = chess.square_file(selected_square)
            row = 7 - chess.square_rank(selected_square)
            pygame.draw.rect(screen, HIGHLIGHT, pygame.Rect(col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE))
        
        for lm in legal_moves:
            col = chess.square_file(lm)
            row = 7 - chess.square_rank(lm)
            pygame.draw.rect(screen, HIGHLIGHT, pygame.Rect(col * SQUARE_SIZE, row * SQUARE_SIZE, SQUARE_SIZE, SQUARE_SIZE), width=5)
        
        draw_pieces(screen, board)
        
        status_surface = font.render(explanation_text, True, (0, 0, 0))
        screen.blit(status_surface, (10, HEIGHT - 60))
        
        turn_surface = font.render(f"Turn: {'White' if board.turn == chess.WHITE else 'Black'}", True, (0, 0, 0))
        screen.blit(turn_surface, (10, HEIGHT - 35))
        
        pygame.display.flip()
        clock.tick(fps)

        if board.is_game_over():
            result_text = f"GAME OVER: {board.result()}"
            if board.is_checkmate():
                result_text += " (Checkmate!)"
            elif board.is_stalemate():
                result_text += " (Stalemate)"
            
            end_surface = font.render(result_text, True, (255, 0, 0))
            text_rect = end_surface.get_rect(center=(WIDTH // 2, HEIGHT // 2))
            screen.blit(end_surface, text_rect)
            pygame.display.flip()
            pygame.time.wait(5000)
            running = False

    pygame.quit()

if __name__ == "__main__":
    main()
