import os
import math
import time
import pygame
import chess
import numpy as np
from tensorflow.keras.models import load_model  # type: ignore
from stockfish import Stockfish

# Configurations
WINDOW_W, WINDOW_H = 900, 640
BOARD_SIZE = 640
SQ = BOARD_SIZE // 8
SIDEBAR_W = WINDOW_W - BOARD_SIZE
SQUARE_SIZE = SQ  # For your image loading code
STOCKFISH_PATH = r"C:\Users\Raghava\Downloads\stockfish-windows-x86-64-avx2\stockfish\stockfish-windows-x86-64-avx2.exe"
RL_MODEL_PATH = "magnus_master_agent.h5.h5"
USE_RL = True
USE_STOCKFISH_SUGGEST = True

# Colors
BG_LIGHT = (235, 235, 208)
BG_DARK = (119, 148, 85)
HILITE = (186, 202, 68)
LAST_SRC_CLR = (255, 240, 105, 110)
LAST_DST_CLR = (255, 210, 60, 130)
PANEL = (18, 22, 28)
TEXT = (230, 235, 240)
ACCENT = (64, 160, 255)
ARROW_COLORS = [(255, 165, 0), (64, 160, 255), (140, 200, 120)]
ARROW_WIDTH = max(4, SQ // 10)
ARROW_HEAD = max(12, SQ // 5)
ARROW_PULSE_PERIOD = 1.6
REANALYZE_AFTER_MOVE = 0.15

pygame.init()
screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
pygame.display.set_caption("Chess Game - RL Opponent with Stockfish Suggestions")
clock = pygame.time.Clock()
fps = 60

# YOUR SIMPLE IMAGE LOADING LOGIC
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

# Fonts
ui_font = pygame.font.SysFont('Segoe UI', 20)
ui_small = pygame.font.SysFont('Segoe UI', 16)

# RL Agent
class GameMasterAgent:
    def __init__(self, model_path):
        self.policy_net = None
        self.model_loaded = False
        try:
            self.policy_net = load_model(model_path, compile=False)
            self.model_loaded = True
            print(f"Loaded RL model from {model_path}")
        except Exception as e:
            print(f"Failed to load RL model: {e}")

    def select_move(self, board):
        if not self.model_loaded:
            return np.random.choice(list(board.legal_moves))
        legal_moves = list(board.legal_moves)
        return np.random.choice(legal_moves)

# Stockfish
sf = None
engine_ok = False
try:
    sf = Stockfish(path=STOCKFISH_PATH, depth=15, parameters={"Threads": 2, "Minimum Thinking Time": 30})
    engine_ok = True
except:
    engine_ok = False

agent = GameMasterAgent(RL_MODEL_PATH) if USE_RL else None

def draw_board():
    for r in range(8):
        for c in range(8):
            color = BG_LIGHT if (r + c) % 2 == 0 else BG_DARK
            pygame.draw.rect(screen, color, pygame.Rect(c * SQ, r * SQ, SQ, SQ))

def draw_pieces(board):
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc:
            f = chess.square_file(sq)
            r = 7 - chess.square_rank(sq)
            x, y = f * SQ, r * SQ
            key = ('w' if pc.color == chess.WHITE else 'b') + pc.symbol().lower()
            if key in PIECE_IMAGES:
                screen.blit(PIECE_IMAGES[key], (x, y))
            else:
                pygame.draw.rect(screen, (200, 200, 200), (x, y, SQ, SQ))

def highlight_overlay(sq, rgba):
    f, r = chess.square_file(sq), 7 - chess.square_rank(sq)
    overlay = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
    overlay.fill(rgba)
    screen.blit(overlay, (f * SQ, r * SQ))

def highlight_border(sq):
    f, r = chess.square_file(sq), 7 - chess.square_rank(sq)
    pygame.draw.rect(screen, HILITE, (f * SQ, r * SQ, SQ, SQ), width=6)

def pos_to_square(mx, my):
    if mx >= BOARD_SIZE or my >= BOARD_SIZE: return None
    return chess.square(mx // SQ, 7 - my // SQ)

def try_move(board, src, dst):
    move = chess.Move(src, dst)
    if move in board.legal_moves:
        board.push(move)
        return True
    for promo in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
        move = chess.Move(src, dst, promotion=promo)
        if move in board.legal_moves:
            board.push(move)
            return True
    return False

def stockfish_top3(board):
    if not engine_ok or not sf: 
        return []
    try:
        sf.set_fen_position(board.fen())
        return sf.get_top_moves(3) or []
    except:
        return []

def sq_center(sq):
    f, r = chess.square_file(sq), 7 - chess.square_rank(sq)
    return (f * SQ + SQ // 2, r * SQ + SQ // 2)

def draw_arrow(src, dst, color, alpha=200):
    x1, y1 = sq_center(src)
    x2, y2 = sq_center(dst)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy) or 1
    ux, uy = dx / length, dy / length
    x2L, y2L = x2 - ux * ARROW_HEAD, y2 - uy * ARROW_HEAD
    surf = pygame.Surface((WINDOW_W, WINDOW_H), pygame.SRCALPHA)
    pygame.draw.line(surf, (*color, alpha), (x1, y1), (x2L, y2L), ARROW_WIDTH)
    left = (-uy, ux)
    right = (uy, -ux)
    p1 = (x2, y2)
    p2 = (x2L + left[0] * ARROW_HEAD * 0.6, y2L + left[1] * ARROW_HEAD * 0.6)
    p3 = (x2L + right[0] * ARROW_HEAD * 0.6, y2L + right[1] * ARROW_HEAD * 0.6)
    pygame.draw.polygon(surf, (*color, alpha), [p1, p2, p3])
    screen.blit(surf, (0, 0))

def pulse_alpha(start):
    t = time.time() - start
    return 110 + int(80 * math.sin(2 * math.pi * t / ARROW_PULSE_PERIOD))

def format_history(board):
    moves = []
    temp = chess.Board()
    for mv in board.move_stack:
        moves.append(temp.san(mv))
        temp.push(mv)
    formatted = []
    for i in range(0, len(moves), 2):
        m1 = moves[i]
        m2 = moves[i+1] if i + 1 < len(moves) else ''
        formatted.append(f"{i//2 + 1}. {m1} {m2}")
    return formatted

def draw_sidebar(arrows, history, side_to_move):
    pygame.draw.rect(screen, PANEL, (BOARD_SIZE, 0, SIDEBAR_W, WINDOW_H))
    x, y = BOARD_SIZE + 14, 14
    screen.blit(ui_font.render("Stockfish Suggestions", True, ACCENT), (x, y))
    y += 30
    screen.blit(ui_font.render(f"To move: {'White' if side_to_move else 'Black'}", True, TEXT), (x, y))
    y += 30
    if arrows:
        for i, mv in enumerate(arrows[:3], 1):
            txt = f"{i}. {mv['Move']} ({mv.get('Centipawn', 0)})"
            screen.blit(ui_small.render(txt, True, TEXT), (x, y))
            y += 20
    else:
        screen.blit(ui_small.render("Analyzing...", True, TEXT), (x, y))
    y += 15
    screen.blit(ui_font.render("Move History", True, ACCENT), (x, y))
    y += 28
    for line in history[-10:]:
        screen.blit(ui_small.render(line, True, TEXT), (x, y))
        y += 18

def main():
    board = chess.Board()
    selected = None
    legal = []
    last_src, last_dst = None, None
    arrows = []
    arrows_start = 0
    arrows_ready = 0
    running = True

    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_r:
                    board.reset()
                    selected = None
                    legal = []
                    last_src = last_dst = None
                    arrows = []
                    arrows_ready = 0
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                sq = pos_to_square(*pygame.mouse.get_pos())
                if sq is None:
                    selected = None
                    legal = []
                else:
                    if selected is None:
                        pc = board.piece_at(sq)
                        if pc and pc.color == chess.WHITE and board.turn == chess.WHITE:
                            selected = sq
                            legal = [m.to_square for m in board.legal_moves if m.from_square == sq]
                    else:
                        if try_move(board, selected, sq):
                            mv = board.move_stack[-1]
                            last_src, last_dst = mv.from_square, mv.to_square
                            arrows = []
                            arrows_ready = time.time() + REANALYZE_AFTER_MOVE
                            selected = None
                            legal = []
                            if not board.is_game_over() and board.turn == chess.BLACK and USE_RL and agent:
                                ai_move = agent.select_move(board)
                                board.push(ai_move)
                                last_src, last_dst = ai_move.from_square, ai_move.to_square
                                arrows = []
                                arrows_ready = time.time() + REANALYZE_AFTER_MOVE
                        else:
                            selected = None
                            legal = []

        screen.fill((255, 255, 255))
        draw_board()
        if last_src is not None:
            highlight_overlay(last_src, LAST_SRC_CLR)
            highlight_overlay(last_dst, LAST_DST_CLR)
        if selected is not None:
            highlight_border(selected)
            for t in legal:
                highlight_border(t)
        draw_pieces(board)

        now = time.time()
        if USE_STOCKFISH_SUGGEST and engine_ok and now >= arrows_ready and not board.is_game_over():
            arrows = stockfish_top3(board)
            if arrows:
                arrows_start = time.time()
                arrows_ready = now + 2.0

        if arrows:
            for i, m in enumerate(arrows[:3]):
                try:
                    move = chess.Move.from_uci(m['Move'])
                    draw_arrow(move.from_square, move.to_square, ARROW_COLORS[i], pulse_alpha(arrows_start))
                except:
                    pass

        move_history = format_history(board)
        draw_sidebar(arrows, move_history, board.turn == chess.WHITE)
        pygame.display.flip()
        clock.tick(fps)

        if board.is_game_over():
            font = pygame.font.SysFont(None, 48)
            result_text = f"GAME OVER: {board.result()}"
            if board.is_checkmate():
                result_text = "Checkmate!"
            elif board.is_stalemate():
                result_text = "Stalemate!"
            end_surf = font.render(result_text, True, (255, 0, 0))
            text_rect = end_surf.get_rect(center=(WINDOW_W // 2, WINDOW_H // 2))
            screen.blit(end_surf, text_rect)
            pygame.display.flip()
            pygame.time.wait(5000)
            running = False

    pygame.quit()

if __name__ == "__main__":
    main()
